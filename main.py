import cv2
import numpy as np
import os
import time

class DeteksiWajahMata:
    def __init__(self, face_cascade_path, eye_cascade_path):
        # Memuat pengklasifikasi Haar Cascade yang telah dilatih sebelumnya [cite: 116]
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        # Inisialisasi variabel untuk menyimpan data wajah [cite: 33]
        self.faces_data = []
        self.dataset_dir = "dataset"
        
        # Buat folder dataset jika belum ada
        if not os.path.exists(self.dataset_dir):
            os.makedirs(self.dataset_dir)

    def deteksi_dan_gambar(self, frame):
        # Mengubah bingkai menjadi skala abu-abu untuk mempermudah deteksi [cite: 41, 47]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Mendeteksi wajah dalam gambar [cite: 120, 123]
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        
        # Looping untuk setiap wajah yang terdeteksi
        for (x, y, w, h) in faces:
            # Menggambar persegi panjang merah di sekitar wajah [cite: 43, 58, 59]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            
            # Mendefinisikan Area of Interest (ROI) untuk mata di dalam area wajah
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            
            # Mendeteksi mata menggunakan pengklasifikasi kaskade mata [cite: 127, 128]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.2, minNeighbors=5)
            
            # Menggambar persegi panjang putih di sekitar mata [cite: 121, 132]
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 255, 255), 2)
                
            # Memotong bagian wajah untuk disimpan [cite: 42, 49]
            crop_img = frame[y:y+h, x:x+w, :]
            
            # Mengubah ukuran potongan menjadi 50x50 piksel 
            resized_img = cv2.resize(crop_img, (50, 50))
            self.simpan_wajah(resized_img)

        # Menampilkan teks jumlah wajah yang tersimpan di layar [cite: 43, 52]
        cv2.putText(frame, f'Data Tersimpan: {len(self.faces_data)}/100', (50, 50), 
                    cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
        
        return frame

    def simpan_wajah(self, img):
        # Menyimpan dalam daftar jika kurang dari 100 gambar 
        if len(self.faces_data) < 100:
            self.faces_data.append(img)
            
            # Menyimpan file fisik ke dalam folder dataset [cite: 148]
            file_name = f"{self.dataset_dir}/wajah_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(file_name, img)

    def jalankan_kamera(self):
        # Mengakses webcam (Parameter 0 mewakili kamera default) [cite: 25, 28]
        video = cv2.VideoCapture(0)
        
        print("Kamera menyala. Tekan 'q' untuk keluar.")
        
        while True:
            # Mengambil umpan video langsung setiap bingkai [cite: 40, 46]
            ret, frame = video.read()
            if not ret:
                print("Gagal mengambil gambar dari kamera.")
                break
                
            # Memproses bingkai untuk deteksi
            frame_hasil = self.deteksi_dan_gambar(frame)
            
            # Menampilkan hasil di layar secara real-time [cite: 39, 61]
            cv2.imshow("Sistem Deteksi Wajah & Mata", frame_hasil)
            
            # Menghentikan program dengan menekan 'q' [cite: 44, 97]
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
                
        # Melepaskan kamera dan tutup jendela OpenCV [cite: 64, 67]
        video.release()
        cv2.destroyAllWindows()
        print(f"Selesai! Total data wajah yang berhasil dikumpulkan: {len(self.faces_data)}")

# --- Eksekusi Program ---
if __name__ == "__main__":
    # Tentukan path file Haar Cascade (sesuaikan dengan lokasi filemu)
    PATH_FACE = 'data/haarcascade_frontalface_default.xml'
    PATH_EYE = 'data/haarcascade_eye.xml'
    
    # Jalankan program jika file model tersedia
    if os.path.exists(PATH_FACE) and os.path.exists(PATH_EYE):
        detektor = DeteksiWajahMata(PATH_FACE, PATH_EYE)
        detektor.jalankan_kamera()
    else:
        print("Error: File Haar Cascade tidak ditemukan di folder 'data/'.")