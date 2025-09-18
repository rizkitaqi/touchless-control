import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import subprocess
import math
import time

class TouchlessHandControl:
    def __init__(self):
        # Inisialisasi MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Pengaturan layar
        self.screen_width, self.screen_height = pyautogui.size()
        
        # Smoothing untuk gerakan kursor
        self.prev_x, self.prev_y = 0, 0
        self.smoothing = 0.7
        
        # Deteksi klik
        self.click_threshold = 40  # Jarak pixel 
        self.last_click_time = 0
        self.click_cooldown = 0.5  # Cooldown 500ms antar klik
        
        # Kontrol volume
        self.volume_threshold_min = 20
        self.volume_threshold_max = 200
        self.last_volume_time = 0
        self.volume_cooldown = 0.1  # Update volume setiap 100ms
        
        # Disable fail-safe pyautogui
        pyautogui.FAILSAFE = False
        
        print("Touchless Hand Control untuk MacOS")
        print("Kontrol:")
        print("- Jari telunjuk: Gerakkan kursor")
        print("- Telunjuk + Tengah mendekat: Klik kiri")
        print("- Telunjuk + Tengah + Manis mendekat: Klik kanan")
        print("- Jarak Ibu jari + Telunjuk: Kontrol volume")
        print("- Tekan 'q' untuk keluar")
        
    def calculate_distance(self, point1, point2):
        """Hitung jarak Euclidean antara dua titik"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def set_volume_macos(self, volume_level):
        """Mengatur volume di macOS menggunakan osascript"""
        try:
            # Volume level antara 0-100
            volume_level = max(0, min(100, volume_level))
            cmd = f"osascript -e 'set volume output volume {volume_level}'"
            subprocess.run(cmd, shell=True, capture_output=True)
        except Exception as e:
            print(f"Error setting volume: {e}")
    
    def detect_gestures(self, landmarks, frame_shape):
        """Deteksi gestur tangan dan kontrol sistem"""
        h, w = frame_shape[:2]
        
        # Konversi landmark ke koordinat pixel
        points = {}
        for id, lm in enumerate(landmarks.landmark):
            x, y = int(lm.x * w), int(lm.y * h)
            points[id] = (x, y)
        
        # Kontrol kursor dengan jari telunjuk (landmark 8)
        if 8 in points:
            index_x, index_y = points[8]
            
            # Mapping koordinat webcam ke layar (flip horizontal)
            screen_x = np.interp(index_x, [0, w], [self.screen_width, 0])
            screen_y = np.interp(index_y, [0, h], [0, self.screen_height])
            
            # Smoothing gerakan kursor
            smooth_x = self.prev_x * self.smoothing + screen_x * (1 - self.smoothing)
            smooth_y = self.prev_y * self.smoothing + screen_y * (1 - self.smoothing)
            
            # Update posisi kursor
            pyautogui.moveTo(smooth_x, smooth_y)
            self.prev_x, self.prev_y = smooth_x, smooth_y
        
        # Deteksi klik kiri (telunjuk + tengah mendekat)
        current_time = time.time()
        if 8 in points and 12 in points and current_time - self.last_click_time > self.click_cooldown:
            distance_left_click = self.calculate_distance(points[8], points[12])
            
            if distance_left_click < self.click_threshold:
                pyautogui.click()
                self.last_click_time = current_time
                print("Klik kiri!")
        
        # Deteksi klik kanan (telunjuk + tengah + manis mendekat)
        if (8 in points and 12 in points and 16 in points and 
            current_time - self.last_click_time > self.click_cooldown):
            
            distance_8_12 = self.calculate_distance(points[8], points[12])
            distance_8_16 = self.calculate_distance(points[8], points[16])
            distance_12_16 = self.calculate_distance(points[12], points[16])
            
            # Semua jari harus saling mendekat
            if (distance_8_12 < self.click_threshold and 
                distance_8_16 < self.click_threshold and 
                distance_12_16 < self.click_threshold):
                
                pyautogui.rightClick()
                self.last_click_time = current_time
                print("Klik kanan!")
        
        # Kontrol volume (jarak ibu jari dan telunjuk)
        if (4 in points and 8 in points and 
            current_time - self.last_volume_time > self.volume_cooldown):
            
            thumb_index_distance = self.calculate_distance(points[4], points[8])
            
            # Mapping jarak ke level volume (0-100)
            if self.volume_threshold_min <= thumb_index_distance <= self.volume_threshold_max:
                volume_level = np.interp(
                    thumb_index_distance,
                    [self.volume_threshold_min, self.volume_threshold_max],
                    [0, 100]
                )
                
                self.set_volume_macos(int(volume_level))
                self.last_volume_time = current_time
                print(f"Volume: {int(volume_level)}%")
        
        return points
    
    def draw_landmarks(self, frame, landmarks, points):
        """Gambar landmark dan informasi di frame"""
        # Gambar semua landmark
        self.mp_drawing.draw_landmarks(frame, landmarks, self.mp_hands.HAND_CONNECTIONS)
        
        # Highlight titik-titik penting
        important_points = [4, 8, 12, 16]  # Ibu jari, telunjuk, tengah, manis
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        
        for i, point_id in enumerate(important_points):
            if point_id in points:
                x, y = points[point_id]
                cv2.circle(frame, (x, y), 8, colors[i], -1)
        
        # Tampilkan jarak untuk klik kiri
        if 8 in points and 12 in points:
            distance = self.calculate_distance(points[8], points[12])
            status = "KLIK KIRI" if distance < self.click_threshold else f"Jarak: {int(distance)}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Tampilkan jarak untuk volume
        if 4 in points and 8 in points:
            distance = self.calculate_distance(points[4], points[8])
            cv2.putText(frame, f"Volume Distance: {int(distance)}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    def run(self):
        """Jalankan aplikasi kontrol touchless"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Tidak dapat mengakses webcam!")
            return
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Tidak dapat membaca frame dari webcam!")
                    break
                
                # Flip frame secara horizontal untuk efek mirror
                # frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Deteksi tangan
                results = self.hands.process(rgb_frame)
                
                # Tambahkan instruksi di frame
                cv2.putText(frame, "Tekan 'q' untuk keluar", (10, frame.shape[0] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Deteksi gestur dan kontrol sistem
                        points = self.detect_gestures(hand_landmarks, frame.shape)
                        
                        # Gambar landmark di frame
                        self.draw_landmarks(frame, hand_landmarks, points)
                
                # Tampilkan frame
                cv2.imshow('Touchless Hand Control - macOS', frame)
                
                # Keluar jika tombol 'q' ditekan
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nProgram dihentikan oleh user.")
        
        finally:
            # Bersihkan resource
            cap.release()
            cv2.destroyAllWindows()
            print("Program selesai.")

def main():
    """Fungsi utama"""
    try:
        controller = TouchlessHandControl()
        controller.run()
    except Exception as e:
        print(f"Error menjalankan program: {e}")

if __name__ == "__main__":
    main()