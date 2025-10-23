from asyncio import Event

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


class ColorSegmenter:
    def __init__(self):
        self.image = None
        self.selected_color = None
        self.selected_point = None
        self.fig = None

        # Параметры чувствительности
        self.rgb_tolerance = 100
        self.hue_tolerance = 10
        self.sat_tolerance = 230
        self.val_tolerance = 230
        self.lab_color_tolerance = 58  # Допуск для LAB пространства
        self.lab_light_tolerance = 100  # Допуск для LAB пространства

    def load_image(self, image_path):
        """Загрузка изображения"""
        self.image = cv2.imread(image_path)
        if self.image is None:
            print(f"Ошибка: не удалось загрузить изображение {image_path}")
            return False

        self.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        print(f"Изображение загружено. Размер: {self.image.shape}")
        return True

    def set_point(self, x, y):
        # Проверяем, что координаты в пределах изображения
        if 0 <= x < self.image.shape[1] and 0 <= y < self.image.shape[0]:
            self.selected_point = (x, y)
            self.selected_color = self.image[y, x].copy()

            print(f"\n=== ВЫБРАН ЦВЕТ В ТОЧКЕ ({x}, {y}) ===")
            print(f"RGB: {self.selected_color}")

            # Конвертируем в HSV
            hsv_color = cv2.cvtColor(np.uint8([[self.selected_color]]), cv2.COLOR_RGB2HSV)[0][0]
            print(f"HSV: {hsv_color}")

            # Конвертируем в LAB
            lab_color = cv2.cvtColor(np.uint8([[self.selected_color]]), cv2.COLOR_RGB2LAB)[0][0]
            print(f"LAB: {lab_color}")

            # Обновляем отображение
            self.update_display()

    def on_click(self, event):
        """Обработчик клика мыши для выбора цвета"""
        if event.inaxes is None:
            return

        if event.button == 1:  # Левая кнопка мыши
            x, y = int(event.xdata), int(event.ydata)
            self.set_point(x, y)

    def create_rgb_mask(self):
        """Создание маски в RGB пространстве"""
        if self.selected_color is None:
            return None

        # Явно преобразуем в int для корректных вычислений
        r = int(self.selected_color[0])
        g = int(self.selected_color[1])
        b = int(self.selected_color[2])

        # Правильное вычисление границ с явным приведением типов
        lower_r = np.uint8(max(0, r - self.rgb_tolerance))
        upper_r = np.uint8(min(255, r + self.rgb_tolerance))
        lower_g = np.uint8(max(0, g - self.rgb_tolerance))
        upper_g = np.uint8(min(255, g + self.rgb_tolerance))
        lower_b = np.uint8(max(0, b - self.rgb_tolerance))
        upper_b = np.uint8(min(255, b + self.rgb_tolerance))

        print(f"RGB диапазон: R({lower_r}-{upper_r}), G({lower_g}-{upper_g}), B({lower_b}-{upper_b})")

        lower = np.array([lower_r, lower_g, lower_b], dtype=np.uint8)
        upper = np.array([upper_r, upper_g, upper_b], dtype=np.uint8)

        mask = cv2.inRange(self.image, lower, upper)
        return mask

    def create_hsv_mask(self):
        """Создание маски в HSV пространстве"""
        if self.selected_color is None:
            return None

        # Конвертируем изображение в HSV
        hsv_image = cv2.cvtColor(self.image, cv2.COLOR_RGB2HSV)

        # Получаем HSV выбранного цвета
        selected_hsv = cv2.cvtColor(np.uint8([[self.selected_color]]), cv2.COLOR_RGB2HSV)[0][0]

        # Явно преобразуем в int для корректных вычислений
        h = int(selected_hsv[0])
        s = int(selected_hsv[1])
        v = int(selected_hsv[2])

        # Правильное вычисление границ для HSV с явным приведением типов
        lower_h = np.uint8(max(0, h - self.hue_tolerance))
        upper_h = np.uint8(min(179, h + self.hue_tolerance))  # Hue в OpenCV: 0-179
        lower_s = np.uint8(max(0, s - self.sat_tolerance))
        upper_s = np.uint8(min(255, s + self.sat_tolerance))
        lower_v = np.uint8(max(0, v - self.val_tolerance))
        upper_v = np.uint8(min(255, v + self.val_tolerance))

        print(f"HSV диапазон: H({lower_h}-{upper_h}), S({lower_s}-{upper_s}), V({lower_v}-{upper_v})")

        # Учитываем циклическую природу Hue (красный цвет может быть около 0 и 180)
        if h < self.hue_tolerance:
            # Для красных цветов (около 0) учитываем обе границы
            lower1 = np.array([0, lower_s, lower_v], dtype=np.uint8)
            upper1 = np.array([np.uint8(h + self.hue_tolerance), upper_s, upper_v], dtype=np.uint8)
            lower2 = np.array([np.uint8(180 - self.hue_tolerance), lower_s, lower_v], dtype=np.uint8)
            upper2 = np.array([180, upper_s, upper_v], dtype=np.uint8)

            mask1 = cv2.inRange(hsv_image, lower1, upper1)
            mask2 = cv2.inRange(hsv_image, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)
            print(f"Двойной диапазон Hue: [0-{h + self.hue_tolerance}] и [{180 - self.hue_tolerance}-180]")
        else:
            lower = np.array([lower_h, lower_s, lower_v], dtype=np.uint8)
            upper = np.array([upper_h, upper_s, upper_v], dtype=np.uint8)
            mask = cv2.inRange(hsv_image, lower, upper)
            print(f"Единый диапазон Hue: [{lower_h}-{upper_h}]")

        return mask

    def create_lab_mask(self):
        """Создание маски в LAB пространстве"""
        if self.selected_color is None:
            return None

        # Конвертируем изображение в LAB
        lab_image = cv2.cvtColor(self.image, cv2.COLOR_RGB2LAB)

        # Получаем LAB выбранного цвета
        selected_lab = cv2.cvtColor(np.uint8([[self.selected_color]]), cv2.COLOR_RGB2LAB)[0][0]

        # Явно преобразуем в int для корректных вычислений
        l_val = int(selected_lab[0])
        a_val = int(selected_lab[1])
        b_val = int(selected_lab[2])

        # Правильное вычисление границ для LAB с явным приведением типов
        lower_l = np.uint8(max(0, l_val - self.lab_light_tolerance))
        upper_l = np.uint8(min(255, l_val + self.lab_light_tolerance))
        lower_a = np.uint8(max(0, a_val - self.lab_color_tolerance))
        upper_a = np.uint8(min(255, a_val + self.lab_color_tolerance))
        lower_b = np.uint8(max(0, b_val - self.lab_color_tolerance))
        upper_b = np.uint8(min(255, b_val + self.lab_color_tolerance))

        print(f"LAB диапазон: L({lower_l}-{upper_l}), A({lower_a}-{upper_a}), B({lower_b}-{upper_b})")

        lower = np.array([lower_l, lower_a, lower_b], dtype=np.uint8)
        upper = np.array([upper_l, upper_a, upper_b], dtype=np.uint8)

        mask = cv2.inRange(lab_image, lower, upper)
        return mask

    def update_display(self):
        """Обновление отображения с результатами сегментации"""
        if self.image is None or self.selected_color is None:
            return

        try:
            # Создаем маски
            rgb_mask = self.create_rgb_mask()
            hsv_mask = self.create_hsv_mask()
            lab_mask = self.create_lab_mask()

            if rgb_mask is None or hsv_mask is None or lab_mask is None:
                return

            # Применяем маски к изображению
            rgb_result = self.image.copy()
            hsv_result = self.image.copy()
            lab_result = self.image.copy()

            # Затемняем невыделенные области
            rgb_result[rgb_mask == 0] = rgb_result[rgb_mask == 0] // 3
            hsv_result[hsv_mask == 0] = hsv_result[hsv_mask == 0] // 3
            lab_result[lab_mask == 0] = lab_result[lab_mask == 0] // 3

            # Создаем изображение с выбранным цветом
            color_sample = np.zeros((50, 200, 3), dtype=np.uint8)
            color_sample[:, :] = self.selected_color

            # Очищаем и перерисовываем
            plt.clf()

            # Основное изображение с точкой выбора
            plt.subplot(2, 4, 1)
            plt.imshow(self.image)
            if self.selected_point:
                plt.plot(self.selected_point[0], self.selected_point[1], 'ro', markersize=8, markeredgewidth=2,
                         markerfacecolor='none')
            plt.title('Исходное изображение\n(кликните для выбора цвета)')
            plt.axis('off')

            # Выбранный цвет
            plt.subplot(2, 4, 2)
            plt.imshow(color_sample)
            plt.title(f'Выбранный цвет\n'
                      f'RGB: {tuple(self.selected_color)}')
            plt.axis('off')

            # RGB маска
            plt.subplot(2, 4, 3)
            plt.imshow(rgb_mask, cmap='gray')
            plt.title('RGB маска')
            plt.axis('off')

            # HSV маска
            plt.subplot(2, 4, 4)
            plt.imshow(hsv_mask, cmap='gray')
            plt.title('HSV маска')
            plt.axis('off')

            # LAB маска
            plt.subplot(2, 4, 5)
            plt.imshow(lab_mask, cmap='gray')
            plt.title('LAB маска')
            plt.axis('off')

            # Результат RGB сегментации
            plt.subplot(2, 4, 6)
            plt.imshow(rgb_result)
            plt.title('RGB результат')
            plt.axis('off')

            # Результат HSV сегментации
            plt.subplot(2, 4, 7)
            plt.imshow(hsv_result)
            plt.title('HSV результат')
            plt.axis('off')

            # Результат LAB сегментации
            plt.subplot(2, 4, 8)
            plt.imshow(lab_result)
            plt.title('LAB результат')
            plt.axis('off')

            plt.tight_layout()
            plt.draw()

        except Exception as e:
            print(f"Ошибка при обновлении отображения: {e}")
            import traceback
            traceback.print_exc()

    def run(self, image_path):
        """Запуск приложения"""
        if not self.load_image(image_path):
            return

        # Создаем графическое окно
        self.fig = plt.figure(figsize=(18, 10))

        # Показываем исходное изображение
        plt.subplot(2, 4, 1)
        plt.imshow(self.image)
        plt.title('Кликните на изображении чтобы выбрать цвет')
        plt.axis('off')

        # Подключаем обработчик кликов
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.set_point(760, 670)

        # Инструкция
        plt.figtext(0.02, 0.98,
                    "ИНСТРУКЦИЯ:\n1. Кликните на изображении чтобы выбрать цвет\n2. Сравните результаты RGB, HSV и LAB",
                    fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        plt.tight_layout()
        plt.show()


def create_test_image():
    """Создание тестового изображения если нет своего"""
    test_image = np.zeros((400, 600, 3), dtype=np.uint8)

    # Разные оттенки красного
    test_image[50:150, 50:150] = [255, 0, 0]  # Чистый красный
    test_image[50:150, 150:250] = [150, 0, 0]  # Темно-красный (тень)
    test_image[50:150, 250:350] = [255, 100, 100]  # Светло-красный (блик)

    # Разные оттенки синего
    test_image[150:250, 50:150] = [0, 0, 255]  # Чистый синий
    test_image[150:250, 150:250] = [0, 0, 150]  # Темно-синий
    test_image[150:250, 250:350] = [100, 100, 255]  # Светло-синий

    # Разные оттенки зеленого
    test_image[250:350, 50:150] = [0, 255, 0]  # Чистый зеленый
    test_image[250:350, 150:250] = [0, 150, 0]  # Темно-зеленый
    test_image[250:350, 250:350] = [100, 255, 100]  # Светло-зеленый

    # Градиент для демонстрации
    for i in range(350, 550):
        intensity = int((i - 350) * 255 / 200)
        test_image[50:150, i] = [intensity, 0, 0]  # Красный градиент
        test_image[150:250, i] = [0, 0, intensity]  # Синий градиент
        test_image[250:350, i] = [0, intensity, 0]  # Зеленый градиент

    cv2.imwrite("test_image.jpg", cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
    print("Создано тестовое изображение: test_image.jpg")
    return "test_image.jpg"


# УКАЖИТЕ ПУТЬ К ВАШЕМУ ИЗОБРАЖЕНИЮ
image_path = "rgb_hsv_test1.jpeg"  # ЗАМЕНИТЕ НА ПУТЬ К ВАШЕМУ ИЗОБРАЖЕНИЮ

# Если изображение не найдено, создаем тестовое
import os

if not os.path.exists(image_path) or image_path == "your_image.jpg":
    print("Создаю тестовое изображение...")
    image_path = create_test_image()

# Запускаем приложения
if __name__ == "__main__":
    segmenter = ColorSegmenter()

    try:
        segmenter.run(image_path)
    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()