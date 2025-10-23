# Імпортуємо необхідні бібліотеки
# Спочатку потрібно встановити їх: pip install roboflow ultralytics
from roboflow import Roboflow
from ultralytics import YOLO
import os

# Крок 1: Завантаження датасету з Roboflow
# Використовуємо публічний датасет "aquarium" з Roboflow 100, який має 638 зображень (більше ніж 100)
# Замініть "YOUR_API_KEY" на ваш API ключ з Roboflow (зареєструйтеся на https://app.roboflow.com/ і отримайте ключ)
rf = Roboflow(api_key="xtEpoukbifT0ISSnK9ci")
project = rf.workspace("roboflow-100").project("aquarium-qlnqy")
dataset = project.version(2).download("yolov8")  # Завантажуємо версію 2 у форматі YOLOv8

# Шлях до завантаженого датасету
dataset_path = dataset.location  # Автоматично визначається Roboflow

# Крок 2: Навчання моделі YOLOv8
# Завантажуємо базову модель YOLOv8n (nano, легка для навчання)
model = YOLO("yolov8n.pt")

# Навчаємо модель на завантаженому датасеті
# data.yaml - це файл конфігурації, який генерується Roboflow
# epochs=50 - кількість епох навчання (можна змінити, але для прикладу 50, щоб не довго)
# imgsz=640 - розмір зображення
results = model.train(
    data=os.path.join(dataset_path, "data.yaml"),
    epochs=50,
    imgsz=640,
    batch=16,  # Розмір батчу, залежно від вашої GPU
    name="custom_aquarium_model"  # Назва для збереження моделі
)

# Після навчання модель зберігається в runs/detect/custom_aquarium_model/
# Ви можете використовувати її для розпізнавання

# Крок 3: Приклад використання навченої моделі для розпізнавання на зображенні
# Завантажуємо навчену модель (шлях до найкращої моделі після навчання)
trained_model = YOLO("runs/detect/custom_aquarium_model/weights/best.pt")

# Шлях до тестового зображення (замініть на свій)
test_image_path = "/1.jpg"  # Наприклад, "test.jpg"

# Виконуємо передбачення
test_results = trained_model.predict(source=test_image_path, conf=0.25)

# Візуалізуємо результати
import cv2
result_matrix = test_results[0].plot()

# Відображаємо результат
cv2.imshow("Результат розпізнавання", result_matrix)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("Модель навчено! Тепер вона може розпізнавати об'єкти з датасету aquarium, такі як риби, акваріумні істоти тощо.")