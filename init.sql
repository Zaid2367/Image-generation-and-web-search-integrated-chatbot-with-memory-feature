CREATE DATABASE IF NOT EXISTS customer_master;
CREATE USER 'customer'@'%' IDENTIFIED BY 'customer123';
GRANT ALL PRIVILEGES ON customer_master.* TO 'customer'@'%';
FLUSH PRIVILEGES;
