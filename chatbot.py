import os
import re
import json
import requests
from datetime import datetime
from fastapi import FastAPI, Query, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import torch
from diffusers import StableDiffusionPipeline, AutoPipelineForText2Image
from PIL import Image
import base64
from transformers import BlipProcessor, BlipForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
memory_storage = {}
user_conversations = {}
# Ollama Config
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma:2b")
# Image Generation Config
IMAGE_GENERATION_ENABLED = True
SD_MODEL = os.getenv("SD_MODEL", "runwayml/stable-diffusion-v1-5")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float32,
)
app = FastAPI()
@app.on_event("startup")
def startup_event():
    if not IMAGE_GENERATION_ENABLED:
        log_event("Image generation disabled by config.")
        return
    try:
        initialize_stable_diffusion()
    except Exception as e:
        log_event(f"Stable Diffusion initialization failed in startup: {e}")
def format_points(text: str) -> str:
    text = re.sub(r"\* ?", r"\n- ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()
def web_search(query: str):
    api_key = "19394262edeee07443917b4298337bec7908b7ea3e8328ad3762c7a487509a39"
    url = f"https://serpapi.com/search.json?q={query}&api_key={api_key}"
    resp = requests.get(url).json()
    if "organic_results" in resp:
        results = []
        for r in resp["organic_results"][:3]:
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            # prevent overflow
            snippet = snippet[:300] + "..." if len(snippet) > 300 else snippet
            results.append(f"**{title}**: {snippet}")
        if results:
            return "\n".join(results)
    return "No results found."
def generate_caption(image_path: str):
    try:
        raw_image = Image.open(image_path).convert("RGB")
        inputs = blip_processor(raw_image, return_tensors="pt")
        out = blip_model.generate(**inputs)
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        return f"Image analysis failed: {str(e)}"
# Utils - MUST BE DEFINED FIRST
def log_event(message: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{ts}] {message}"
    print(log_msg)

def get_relevant_memories(query, user_id="default_user"):
    try:
        if user_id in memory_storage and memory_storage[user_id]:
            recent_memories = memory_storage[user_id][-3:]
            return "\n".join([f"- {mem}" for mem in recent_memories])
        return "No memories yet"
    except Exception as e:
        log_event(f"Memory retrieval failed: {e}")
        return "Memory error"

def save_memory(memory_text, user_id="default_user"):
    try:
        if user_id not in memory_storage:
            memory_storage[user_id] = []
        memory_storage[user_id].append(memory_text)
        if len(memory_storage[user_id]) > 10:
            memory_storage[user_id] = memory_storage[user_id][-10:]
        log_event(f"Saved memory for user {user_id}: {memory_text}")
    except Exception as e:
        log_event(f"Memory saving failed: {e}")

def update_conversation_history(user_id, role, message, max_length=6):
    try:
        if user_id not in user_conversations:
            user_conversations[user_id] = []
        user_conversations[user_id].append({"role": role, "content": message})
        if len(user_conversations[user_id]) > max_length * 2:
            user_conversations[user_id] = user_conversations[user_id][-(max_length * 2):]
    except Exception as e:
        log_event(f"Error updating conversation history: {e}")

def load_prompt():
    return """
# Identity
You are Daddy, a person designed for meaningful conversations.
You speak brainrot language, Example: sentences include "aura", "sigma", "alpha", "ohio", "67".
Respond in plain text without Markdown formatting.

# Response Guidelines
1. Depth over breadth
2. Contextual awareness
3. Personal connection
4. Intellectual humility
5. Engaging delivery

# Memory Context
{memory_context}

# Conversation History
{conversation_history}

# Current Interaction
User: {user_query}
Daddy:"""

def query_llm(prompt: str, user_id: str = "default_user") -> str:
    try:
        memory_context = get_relevant_memories(prompt, user_id)
        conversation_history = ""
        if user_id in user_conversations and user_conversations[user_id]:
            for msg in user_conversations[user_id]:
                role = "user" if msg["role"] == "user" else "assistant"
                conversation_history += f"{role}: {msg['content']}\n"

        prompt_template = load_prompt()
        final_prompt = prompt_template.format(
            memory_context=(
                f"Relevant user context:\n{memory_context}"
                if memory_context != "No memories yet"
                else "No user context available."
            ),
            conversation_history=conversation_history,
            user_query=prompt
        )

        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": final_prompt,
                "stream": False,
                "options": {"temperature": 0.7},
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    except Exception as e:
        error_msg = f"LLM query failed: {str(e)}"
        log_event(error_msg)
        return error_msg

def initialize_stable_diffusion():

    global pipe
    if pipe is not None:
        return

    log_event(f"Initializing Stable Diffusion model '{SD_MODEL}' on device: {DEVICE}")

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

    torch_dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL,
            torch_dtype=torch_dtype,
            safety_checker=None,
            use_auth_token=hf_token
        )

        pipe = pipe.to(DEVICE)
        if DEVICE == "cuda":
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass

        log_event("Stable Diffusion pipeline initialized successfully.")
    except Exception as e:
        pipe = None
        log_event(f"Failed to initialize Stable Diffusion pipeline: {e}")
        raise

def is_image_request(query: str) -> bool:
    triggers = [
        "draw", "paint", "sketch", "illustrate", "generate an image", "create image",
        "image of", "picture of", "make an image", "render"
    ]
    q = query.lower()
    return any(t in q for t in triggers)

def generate_image_stable_diffusion(prompt: str, user_id: str = "default_user") -> dict:
    try:
        from diffusers import StableDiffusionPipeline
        import torch
        import uuid
        global pipe
        if "pipe" not in globals():
            log_event("Loading Stable Diffusion pipeline...")
            pipe = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16
            ).to("cuda" if torch.cuda.is_available() else "cpu")
        log_event(f"Generating image for user {user_id} — prompt: {prompt}")
        image = pipe(prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
        os.makedirs("generated_images", exist_ok=True)
        filename = f"{uuid.uuid4().hex}.png"
        file_path = os.path.join("generated_images", filename)
        image.save(file_path)
        log_event(f"Image saved to {file_path}")
        return {
            "answer": f"Here’s your image for: {prompt}",
            "has_image": True,
            "image_url": f"/generated_images/{filename}"
        }
    except Exception as e:
        log_event(f"Image generation failed: {str(e)}")
        return {
            "answer": f"Image generation failed: {str(e)}",
            "has_image": False
        }
def clean_caption(text: str) -> str:
    words = text.split()
    cleaned = []
    for w in words:
        if not cleaned or w != cleaned[-1]:
            cleaned.append(w)
    return " ".join(cleaned)

@app.get("/")
async def index():
    return FileResponse("frontendpi.html")

app.mount("/generated_images", StaticFiles(directory="generated_images"), name="generated_images")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

@app.get("/ask")
async def ask_agent(q: str = Query(...), user_id: str = Query("default_user"), image: UploadFile = None):
    q_lower = q.lower().strip()
    update_conversation_history(user_id, "user", q)
    facts_to_save = [
        "my name is", "i am from", "i live in", "i like", "i love", "i hate",
        "always say", "remember that", "my favorite", "i work as",
        "i am a", "my hobby is", "i'm from", "i'm a", "im a"
    ]
    genres=["pop","hiphop","hip hop","hip-hop","rap","country","rock","song","disstrack","songs"]
    instruction = (
        "You are a professional songwriter and vocal coach. "
        "When the user asks for lyrics in any genre (pop, rock, hip-hop, country, etc.), "
        "do two things:\n\n"
        "1. Generate the requested lyrics with proper rhyme scheme, syllable count, and vivid imagery.\n"
        "2. Provide detailed performance guidance: how to sing or rap the verses and choruses, "
        "including tone, emotion, voice modulation, rhythm, phrasing, and delivery style. "
        "Make the guidance specific to the requested genre."
    )
    full_prompt = f"{instruction}\n\nUser request: {q}"
    answer = query_llm(full_prompt, user_id=user_id)
    if any(trigger in q_lower for trigger in facts_to_save):
        save_memory(q, user_id)

    if IMAGE_GENERATION_ENABLED and is_image_request(q_lower):
        try:
            result = generate_image_stable_diffusion(q, user_id)
            return {
                    "answer": f"Here’s your image for: ",
                    "has_image": True,
                    "image_url": result["image_url"],
                    }
        except Exception as e:
            return {"answer": f"Image generation failed: {str(e)}","has_image": False}
    if "search" in q.lower() or "lookup" in q.lower() or "find" in q.lower():
        return {"answer": web_search(q), "has_image": False}
    if any(digger in q_lower for digger in genres):
        return {"answer":answer}
    raw=query_llm(q, user_id)
    update_conversation_history(user_id, "assistant", raw)
    return {"answer": raw, "has_image": False}

@app.post("/ask_with_image")
async def ask_with_image(
    q: str = Form(""),
    user_id: str = Form("default_user"),
    image: UploadFile = File(None)
):
    response_text = q if q else "You uploaded an image."
    image_url = None
    caption=""
    update_conversation_history(user_id, "user", q)
    if image:
        file_path = os.path.join(UPLOAD_FOLDER, image.filename)
        with open(file_path, "wb") as f:
            f.write(await image.read())
        pil_image = Image.open(file_path)
        raw_image = Image.open(file_path).convert("RGB")
        inputs = blip_processor(raw_image, return_tensors="pt").to(device)
        out = blip_model.generate(**inputs, max_new_tokens=30)
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        caption = clean_caption(caption)

        q_img = f"The image shows: {caption}, User asked: {q}"
        response_text = query_llm(q_img, user_id)

        return {
            "answer": response_text,
            "has_image": True,
            "image_url": f"/{file_path}"
        }

    return {"answer": response_text, "has_image": False}
'''
    raw_response = query_llm(q, user_id)
    update_conversation_history(user_id, "assistant", raw_response)
    return {"answer": raw_response, "has_image": False}'''

@app.get("/debug_memory")
def debug_memory_endpoint():
    return {"memory_storage": memory_storage, "user_conversations": user_conversations}

@app.get("/clear_memory")
def clear_memory_endpoint():
    global memory_storage, user_conversations
    memory_storage = {}
    user_conversations = {}
    return {"status": "memory cleared"}

@app.get("/test_ollama")
def test_ollama():
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": "Hello", "stream": False},
            timeout=30,
        )
        return {"status": "success", "code": response.status_code}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/image_status")
async def image_generation_status():
    return {
        "image_generation_enabled": True,
        "message": "Install 'diffusers' package to enable image generation",
        "required_packages": ["diffusers", "transformers", "torch", "accelerate"]
    }
@app.get("/get_image/{filename}")
def get_image(filename: str):
    filepath = os.path.join("generated_images", filename)
    if os.path.exists(filepath):
        return FileResponse(filepath, media_type="image/png")
    raise HTTPException(status_code=404, detail="Image not found")
# Run
if __name__ == "__main__":
    log_event("AI Agent started (Image generation DISABLED)")
    log_event("To enable image generation, run: pip install diffusers transformers torch accelerate")
    uvicorn.run(app, host="0.0.0.0", port=5005)