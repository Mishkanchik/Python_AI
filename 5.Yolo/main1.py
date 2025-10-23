# Імпортуємо необхідні бібліотеки
import cv2  # Для роботи з відео та зображеннями
from ultralytics import YOLO  # Для розпізнавання об'єктів за допомогою YOLO
import os  # Для роботи з файловою системою (створення папки)

# Шлях до відео файлу (замініть на свій шлях до відео)
video_path = "test.mp4"  # Наприклад, "video.mp4"

# Створюємо вихідну папку "images", якщо вона не існує
output_folder = "images"
os.makedirs(output_folder, exist_ok=True)

# Завантаження попередньо навченого файлу моделі YOLOv8n
model = YOLO("yolov8n.pt")  # Завантаження моделі (завантажиться з інтернету, якщо немає локально)

# Відкриваємо відео файл
cap = cv2.VideoCapture(video_path)

# Лічильник фреймів
frame_count = 0

# Обробляємо відео по фреймах
while cap.isOpened():
    ret, frame = cap.read()  # Читаємо наступний фрейм
    if not ret:
        break  # Якщо фрейми закінчилися, виходимо з циклу

    # Виконуємо передбачення на фреймі з порогом довіри 0.25
    results = model.predict(source=frame, conf=0.25)

    # Візуалізуємо результати (малюємо bounding boxes та мітки)
    annotated_frame = results[0].plot()

    # Зберігаємо анотований фрейм як зображення у папці "images"
    output_path = os.path.join(output_folder, f"frame_{frame_count}.jpg")
    cv2.imwrite(output_path, annotated_frame)

    frame_count += 1  # Збільшуємо лічильник

# Звільняємо ресурси
cap.release()

print(f"Розпізнавання завершено. Усі {frame_count} зображень збережено у папці '{output_folder}'.")