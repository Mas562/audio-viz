"""
Визуализатор музыки с FFT анализом в реальном времени
Поддержка микрофона и аудиофайлов, различные стили визуализации
"""

import pygame
import numpy as np
from scipy.fft import fft
from scipy.io import wavfile
import threading
import queue
import math
import colorsys
import os

# Настройки аудио
CHUNK = 2048
RATE = 44100


class AudioSource:
    """Базовый класс источника аудио"""

    def __init__(self):
        self.running = False
        self.audio_queue = queue.Queue(maxsize=10)

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def get_data(self):
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None


class MicrophoneSource(AudioSource):
    """Источник аудио с микрофона"""

    def __init__(self):
        super().__init__()
        self.stream = None
        self.pyaudio = None

    def start(self):
        super().start()
        try:
            import pyaudio
            self.pyaudio = pyaudio.PyAudio()
            self.stream = self.pyaudio.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK,
                stream_callback=self._callback
            )
            self.stream.start_stream()
            return True
        except Exception as e:
            print(f"Ошибка микрофона: {e}")
            print("Используем симуляцию аудио")
            self._start_simulation()
            return True

    def _callback(self, in_data, frame_count, time_info, status):
        import pyaudio
        data = np.frombuffer(in_data, dtype=np.float32)
        if not self.audio_queue.full():
            self.audio_queue.put(data)
        return (in_data, pyaudio.paContinue)

    def _start_simulation(self):
        """Симуляция аудио если нет микрофона"""

        def simulate():
            t = 0
            while self.running:
                # Генерируем интересный сигнал
                samples = np.zeros(CHUNK)
                for freq in [60, 120, 250, 500, 1000, 2000, 4000]:
                    amp = np.random.uniform(0.1, 0.5)
                    phase = np.random.uniform(0, 2 * np.pi)
                    samples += amp * np.sin(2 * np.pi * freq *
                                            np.arange(CHUNK) / RATE + phase + t)

                # Добавляем "бит"
                if int(t * 2) % 2 == 0:
                    samples[:CHUNK // 4] += 0.5 * np.sin(
                        2 * np.pi * 80 * np.arange(CHUNK // 4) / RATE)

                samples = samples / np.max(np.abs(samples) + 0.001)
                if not self.audio_queue.full():
                    self.audio_queue.put(samples.astype(np.float32))
                t += CHUNK / RATE
                pygame.time.wait(int(1000 * CHUNK / RATE))

        threading.Thread(target=simulate, daemon=True).start()

    def stop(self):
        super().stop()
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.pyaudio:
            self.pyaudio.terminate()


class FileSource(AudioSource):
    """Источник аудио из файла"""

    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath
        self.data = None
        self.position = 0
        self.file_rate = RATE

    def start(self):
        super().start()
        try:
            # Загружаем WAV файл
            self.file_rate, data = wavfile.read(self.filepath)

            # Конвертируем в моно float32
            if len(data.shape) > 1:
                data = data.mean(axis=1)

            if data.dtype == np.int16:
                self.data = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                self.data = data.astype(np.float32) / 2147483648.0
            else:
                self.data = data.astype(np.float32)

            # Запускаем поток чтения
            threading.Thread(target=self._read_loop, daemon=True).start()
            return True
        except Exception as e:
            print(f"Ошибка загрузки файла: {e}")
            return False

    def _read_loop(self):
        while self.running and self.position < len(self.data):
            chunk = self.data[self.position:self.position + CHUNK]
            if len(chunk) < CHUNK:
                chunk = np.pad(chunk, (0, CHUNK - len(chunk)))

            if not self.audio_queue.full():
                self.audio_queue.put(chunk)

            self.position += CHUNK
            # Синхронизация с реальным временем
            pygame.time.wait(int(1000 * CHUNK / self.file_rate))

        self.position = 0  # Зацикливаем


class FFTAnalyzer:
    """Анализатор FFT"""

    def __init__(self, num_bands=64):
        self.num_bands = num_bands
        self.spectrum = np.zeros(num_bands)
        self.smoothed = np.zeros(num_bands)
        self.peak = np.zeros(num_bands)
        self.beat_detected = False
        self.beat_energy = 0
        self.energy_history = []
        self.history_size = 43  # ~1 секунда при 44100/2048

    def analyze(self, data):
        if data is None:
            return

        # Применяем окно Ханна
        windowed = data * np.hanning(len(data))

        # FFT
        fft_data = np.abs(fft(windowed))[:len(data) // 2]

        # Группируем в полосы (логарифмическая шкала)
        freq_bands = np.logspace(np.log10(20), np.log10(RATE // 2),
                                 self.num_bands + 1)
        freq_indices = (freq_bands / (RATE / len(data))).astype(int)
        freq_indices = np.clip(freq_indices, 0, len(fft_data) - 1)

        for i in range(self.num_bands):
            start, end = freq_indices[i], freq_indices[i + 1]
            if end > start:
                self.spectrum[i] = np.mean(fft_data[start:end])
            else:
                self.spectrum[i] = fft_data[start] if start < len(fft_data) else 0

        # Нормализация
        max_val = np.max(self.spectrum) + 0.001
        self.spectrum = self.spectrum / max_val

        # Сглаживание
        self.smoothed = self.smoothed * 0.7 + self.spectrum * 0.3

        # Пики с падением
        self.peak = np.maximum(self.peak - 0.02, self.smoothed)

        # Детекция бита (анализ низких частот)
        bass_energy = np.mean(self.spectrum[:8])
        self.energy_history.append(bass_energy)
        if len(self.energy_history) > self.history_size:
            self.energy_history.pop(0)

        avg_energy = np.mean(self.energy_history) if self.energy_history else 0
        self.beat_detected = bass_energy > avg_energy * 1.5 and bass_energy > 0.3
        self.beat_energy = bass_energy


class Particle:
    """Частица для визуализации"""

    def __init__(self, x, y, color, velocity, life=60):
        self.x = x
        self.y = y
        self.color = color
        self.vx, self.vy = velocity
        self.life = life
        self.max_life = life

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.1  # Гравитация
        self.life -= 1
        return self.life > 0

    def draw(self, screen):
        alpha = self.life / self.max_life
        radius = max(1, int(4 * alpha))
        color = tuple(int(c * alpha) for c in self.color)
        pygame.draw.circle(screen, color, (int(self.x), int(self.y)), radius)


class MusicVisualizer:
    """Главный класс визуализатора"""

    STYLE_BARS = 0
    STYLE_WAVE = 1
    STYLE_CIRCLE = 2
    STYLE_PARTICLES = 3
    STYLE_SPECTRUM_3D = 4
    STYLE_NAMES = ["Бары", "Волны", "Круг", "Частицы", "3D Спектр"]

    def __init__(self, width=1200, height=700):
        pygame.init()
        pygame.display.set_caption("🎵 Визуализатор музыки")

        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.analyzer = FFTAnalyzer(num_bands=64)
        self.audio_source = None

        self.style = self.STYLE_BARS
        self.particles = []
        self.wave_history = []
        self.spectrum_history = []
        self.hue = 0
        self.beat_scale = 1.0

        # Шрифты
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)

    def hsv_to_rgb(self, h, s, v):
        """Конвертация HSV в RGB"""
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return int(r * 255), int(g * 255), int(b * 255)

    def draw_bars(self):
        """Стиль: Частотные бары"""
        num_bars = len(self.analyzer.smoothed)
        bar_width = (self.width - 100) // num_bars

        for i, (value, peak) in enumerate(zip(self.analyzer.smoothed,
                                              self.analyzer.peak)):
            x = 50 + i * bar_width
            height = int(value * (self.height - 150) * self.beat_scale)
            peak_y = self.height - 100 - int(peak * (self.height - 150))

            # Цвет зависит от частоты и амплитуды
            hue = (self.hue + i / num_bars * 0.5) % 1.0
            color = self.hsv_to_rgb(hue, 0.8, 0.9)

            # Бар с градиентом
            rect = pygame.Rect(x, self.height - 100 - height,
                               bar_width - 2, height)
            pygame.draw.rect(self.screen, color, rect)

            # Светящийся эффект
            glow_color = self.hsv_to_rgb(hue, 0.5, 1.0)
            pygame.draw.rect(self.screen, glow_color, rect, 1)

            # Пик
            pygame.draw.line(self.screen, (255, 255, 255),
                             (x, peak_y), (x + bar_width - 2, peak_y), 2)

    def draw_wave(self):
        """Стиль: Волны"""
        self.wave_history.append(self.analyzer.smoothed.copy())
        if len(self.wave_history) > 50:
            self.wave_history.pop(0)

        center_y = self.height // 2

        for idx, wave in enumerate(self.wave_history):
            alpha = (idx + 1) / len(self.wave_history)
            points = []

            for i, value in enumerate(wave):
                x = int(50 + i * (self.width - 100) / len(wave))
                y = center_y + int(value * 200 * math.sin(i * 0.3 + idx * 0.2)
                                   * self.beat_scale)
                points.append((x, y))

            if len(points) > 1:
                hue = (self.hue + idx * 0.02) % 1.0
                color = self.hsv_to_rgb(hue, 0.8, alpha)
                pygame.draw.lines(self.screen, color, False, points,
                                  max(1, int(3 * alpha)))

        # Зеркальная волна
        for idx, wave in enumerate(self.wave_history[-10:]):
            alpha = (idx + 1) / 10
            points = []
            for i, value in enumerate(wave):
                x = int(50 + i * (self.width - 100) / len(wave))
                y = center_y - int(value * 200 * math.sin(i * 0.3 + idx * 0.2)
                                   * self.beat_scale)
                points.append((x, y))

            if len(points) > 1:
                hue = (self.hue + 0.5 + idx * 0.02) % 1.0
                color = self.hsv_to_rgb(hue, 0.8, alpha * 0.5)
                pygame.draw.lines(self.screen, color, False, points,
                                  max(1, int(2 * alpha)))

    def draw_circle(self):
        """Стиль: Круговой спектр"""
        center_x, center_y = self.width // 2, self.height // 2
        base_radius = 150 * self.beat_scale

        num_points = len(self.analyzer.smoothed) * 2

        # Внешний круг
        points_outer = []
        points_inner = []

        for i in range(num_points):
            angle = (i / num_points) * 2 * math.pi - math.pi / 2
            idx = i % len(self.analyzer.smoothed)
            value = self.analyzer.smoothed[idx]

            r_outer = base_radius + value * 200
            r_inner = base_radius - value * 50

            x_outer = center_x + r_outer * math.cos(angle)
            y_outer = center_y + r_outer * math.sin(angle)
            x_inner = center_x + r_inner * math.cos(angle)
            y_inner = center_y + r_inner * math.sin(angle)

            points_outer.append((x_outer, y_outer))
            points_inner.append((x_inner, y_inner))

            # Линии от центра
            hue = (self.hue + i / num_points) % 1.0
            color = self.hsv_to_rgb(hue, 0.8, 0.7 + value * 0.3)
            pygame.draw.line(self.screen, color,
                             (x_inner, y_inner), (x_outer, y_outer), 2)

        # Соединяем внешние точки
        if len(points_outer) > 2:
            hue = self.hue
            color = self.hsv_to_rgb(hue, 0.6, 0.9)
            pygame.draw.polygon(self.screen, color, points_outer, 3)

        # Центральный круг
        pygame.draw.circle(self.screen, self.hsv_to_rgb(self.hue, 0.5, 0.8),
                           (center_x, center_y), int(base_radius * 0.3))

    def draw_particles(self):
        """Стиль: Частицы"""
        # Создаём новые частицы на основе спектра
        for i, value in enumerate(self.analyzer.smoothed):
            if value > 0.3 and np.random.random() < value * 0.5:
                x = 50 + i * (self.width - 100) // len(self.analyzer.smoothed)
                y = self.height - 100

                hue = (self.hue + i / len(self.analyzer.smoothed)) % 1.0
                color = self.hsv_to_rgb(hue, 0.8, 0.9)

                velocity = (np.random.uniform(-2, 2),
                            -value * 15 * self.beat_scale)

                self.particles.append(Particle(x, y, color, velocity))

        # Бит создаёт взрыв частиц
        if self.analyzer.beat_detected:
            for _ in range(20):
                x = self.width // 2 + np.random.randint(-100, 100)
                y = self.height // 2
                angle = np.random.uniform(0, 2 * np.pi)
                speed = np.random.uniform(5, 15)
                velocity = (speed * math.cos(angle), speed * math.sin(angle))
                color = self.hsv_to_rgb(self.hue, 0.9, 1.0)
                self.particles.append(Particle(x, y, color, velocity, life=40))

        # Обновляем и рисуем частицы
        self.particles = [p for p in self.particles if p.update()]
        for particle in self.particles[-500:]:  # Ограничиваем количество
            particle.draw(self.screen)

    def draw_spectrum_3d(self):
        """Стиль: 3D спектр"""
        self.spectrum_history.append(self.analyzer.smoothed.copy())
        if len(self.spectrum_history) > 30:
            self.spectrum_history.pop(0)

        # Рисуем слои спектра с перспективой
        for z, spectrum in enumerate(self.spectrum_history):
            depth = z / len(self.spectrum_history)
            y_offset = 400 - z * 8
            scale = 0.5 + depth * 0.5

            points = []
            for i, value in enumerate(spectrum):
                x = int(self.width * 0.1 + i * (self.width * 0.8) /
                        len(spectrum) * scale + (1 - scale) * self.width * 0.4)
                y = int(y_offset - value * 150 * scale * self.beat_scale)
                points.append((x, y))

            if len(points) > 1:
                hue = (self.hue + depth * 0.3) % 1.0
                alpha = 0.3 + depth * 0.7
                color = self.hsv_to_rgb(hue, 0.7, alpha)
                pygame.draw.lines(self.screen, color, False, points,
                                  max(1, int(3 * depth)))

                # Заполнение
                bottom_points = [(p[0], y_offset) for p in points]
                fill_points = points + bottom_points[::-1]
                fill_surface = pygame.Surface((self.width, self.height),
                                              pygame.SRCALPHA)
                fill_color = (*color, int(50 * alpha))
                pygame.draw.polygon(fill_surface, fill_color, fill_points)
                self.screen.blit(fill_surface, (0, 0))

    def draw_ui(self):
        """Отрисовка интерфейса"""
        # Фон для UI
        ui_bg = pygame.Surface((self.width, 50), pygame.SRCALPHA)
        ui_bg.fill((0, 0, 0, 150))
        self.screen.blit(ui_bg, (0, 0))

        # Название стиля
        style_text = self.font.render(
            f"Стиль: {self.STYLE_NAMES[self.style]} (←/→)", True, (255, 255, 255))
        self.screen.blit(style_text, (20, 10))

        # Индикатор бита
        if self.analyzer.beat_detected:
            pygame.draw.circle(self.screen, (255, 50, 50),
                               (self.width - 100, 25), 15)
            beat_text = self.small_font.render("BEAT!", True, (255, 255, 255))
            self.screen.blit(beat_text, (self.width - 80, 15))

        # Подсказки
        help_text = self.small_font.render(
            "M: Микрофон | F: Файл | 1-5: Стили | ESC: Выход",
            True, (200, 200, 200))
        self.screen.blit(help_text, (self.width // 2 - 150, self.height - 30))

        # Индикатор источника
        source_name = "Микрофон" if isinstance(self.audio_source, MicrophoneSource) \
            else "Файл" if isinstance(self.audio_source, FileSource) \
            else "Нет источника"
        source_text = self.small_font.render(f"Источник: {source_name}",
                                             True, (150, 255, 150))
        self.screen.blit(source_text, (self.width - 200, 10))

    def run(self):
        """Главный цикл"""
        # Запускаем с микрофона по умолчанию
        self.audio_source = MicrophoneSource()
        self.audio_source.start()

        running = True
        while running:
            # Обработка событий
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_RIGHT:
                        self.style = (self.style + 1) % 5
                    elif event.key == pygame.K_LEFT:
                        self.style = (self.style - 1) % 5
                    elif event.key in [pygame.K_1, pygame.K_2, pygame.K_3,
                                       pygame.K_4, pygame.K_5]:
                        self.style = event.key - pygame.K_1
                    elif event.key == pygame.K_m:
                        # Переключение на микрофон
                        if self.audio_source:
                            self.audio_source.stop()
                        self.audio_source = MicrophoneSource()
                        self.audio_source.start()
                    elif event.key == pygame.K_f:
                        # Выбор файла (простой ввод)
                        print("Введите путь к WAV файлу:")
                        filepath = input().strip()
                        if os.path.exists(filepath):
                            if self.audio_source:
                                self.audio_source.stop()
                            self.audio_source = FileSource(filepath)
                            if not self.audio_source.start():
                                self.audio_source = MicrophoneSource()
                                self.audio_source.start()

            # Получаем аудио данные
            if self.audio_source:
                data = self.audio_source.get_data()
                self.analyzer.analyze(data)

            # Обновление визуализации
            self.hue = (self.hue + 0.002) % 1.0

            # Эффект бита
            if self.analyzer.beat_detected:
                self.beat_scale = 1.2
            else:
                self.beat_scale = max(1.0, self.beat_scale - 0.02)

            # Отрисовка
            self.screen.fill((10, 10, 20))

            # Рисуем текущий стиль
            if self.style == self.STYLE_BARS:
                self.draw_bars()
            elif self.style == self.STYLE_WAVE:
                self.draw_wave()
            elif self.style == self.STYLE_CIRCLE:
                self.draw_circle()
            elif self.style == self.STYLE_PARTICLES:
                self.draw_particles()
            elif self.style == self.STYLE_SPECTRUM_3D:
                self.draw_spectrum_3d()

            self.draw_ui()

            pygame.display.flip()
            self.clock.tick(60)

        # Очистка
        if self.audio_source:
            self.audio_source.stop()
        pygame.quit()


if __name__ == "__main__":
    print("🎵 Визуализатор музыки")
    print("=" * 40)
    print("Управление:")
    print("  ←/→ или 1-5: Смена стиля")
    print("  M: Микрофон")
    print("  F: Загрузить WAV файл")
    print("  ESC: Выход")
    print("=" * 40)

    visualizer = MusicVisualizer()
    visualizer.run()