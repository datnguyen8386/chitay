# chitay
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
import os
import random
import threading

class PalmReadingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🔮 Ứng dụng Nhận dạng Đường Chỉ Tay")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        self.model = None
        self.current_image = None
        self.processed_image = None
        
        self.palm_types = {
            0: {'name': 'Đường Tình Cảm', 'predictions': {'wealth': 'Trung bình - Bạn sẽ có cuộc sống tài chính ổn định nhờ vào sự hỗ trợ từ người thân.', 'love': 'Xuất sắc - Đường tình cảm rõ ràng báo hiệu một tình yêu bền vững và hạnh phúc.', 'health': 'Tốt - Sức khỏe tim mạch tốt, tuổi thọ khoảng 75-80 tuổi.', 'career': 'Phát triển - Công việc liên quan đến con người sẽ mang lại thành công.'}},
            1: {'name': 'Đường Trí Tuệ', 'predictions': {'wealth': 'Rất tốt - Trí thông minh sẽ giúp bạn tạo ra nhiều nguồn thu nhập.', 'love': 'Tốt - Bạn sẽ tìm được người phù hợp thông qua sự hiểu biết sâu sắc.', 'health': 'Trung bình - Cần chú ý nghỉ ngơi để tránh stress, tuổi thọ khoảng 70-75 tuổi.', 'career': 'Thành công - Sự nghiệp trong lĩnh vực trí tuệ như giáo dục, công nghệ sẽ phát triển mạnh.'}},
            2: {'name': 'Đường Sinh Mệnh', 'predictions': {'wealth': 'Ổn định - Cuộc sống không giàu có nhưng không thiếu thốn.', 'love': 'Bình thường - Tình yêu đến muộn nhưng bền chặt.', 'health': 'Rất tốt - Sức khỏe dồi dào, tuổi thọ cao khoảng 80-85 tuổi.', 'career': 'Từ từ phát triển - Sự nghiệp ổn định và bền vững theo thời gian.'}},
            3: {'name': 'Đường Vận Mệnh', 'predictions': {'wealth': 'Xuất sắc - Vận may trong tài chính, có cơ hội làm giàu lớn.', 'love': 'Thăng trầm - Tình yêu có nhiều biến động nhưng cuối cùng sẽ hạnh phúc.', 'health': 'Tốt - Ít bệnh tật, tuổi thọ khoảng 75-80 tuổi.', 'career': 'Bứt phá - Sự nghiệp sẽ có những bước ngoặt lớn và thành công.'}},
            4: {'name': 'Đường Tài Lộc', 'predictions': {'wealth': 'Rất giàu có - Khả năng tích lũy tài sản và đầu tư thành công.', 'love': 'Cần cân bằng - Đừng để tiền bạc ảnh hưởng đến tình cảm.', 'health': 'Trung bình - Cần chú ý sức khỏe do áp lực công việc, tuổi thọ khoảng 70-75 tuổi.', 'career': 'Thành đạt - Kinh doanh và đầu tư sẽ mang lại lợi nhuận lớn.'}}
        }
        
        self.setup_ui()
        self.create_model()
        self.load_and_train_model()

    def setup_ui(self):
        title_frame = tk.Frame(self.root, bg='#f0f0f0')
        title_frame.pack(pady=20)
        
        title_label = tk.Label(title_frame, text="🔮 Ứng dụng Nhận dạng Đường Chỉ Tay", font=('Arial', 24, 'bold'), bg='#f0f0f0', fg='#2c3e50')
        title_label.pack()
        
        subtitle_label = tk.Label(title_frame, text="Sử dụng AI để phân tích đường chỉ tay và dự đoán tương lai", font=('Arial', 12), bg='#f0f0f0', fg='#7f8c8d')
        subtitle_label.pack()
        
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(expand=True, fill='both', padx=20)
        
        left_frame = tk.LabelFrame(main_frame, text="Tải ảnh và phân tích", font=('Arial', 14, 'bold'), bg='white', fg='#2c3e50', padx=10, pady=10)
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        button_frame = tk.Frame(left_frame, bg='white')
        button_frame.pack(pady=10)
        
        self.upload_btn = tk.Button(button_frame, text="📁 Chọn ảnh", command=self.upload_image, bg='#3498db', fg='white', font=('Arial', 12, 'bold'), padx=20, pady=10, cursor='hand2')
        self.upload_btn.pack(side='left', padx=5)
        
        self.analyze_btn = tk.Button(button_frame, text="🔍 Phân tích", command=self.analyze_palm, bg='#27ae60', fg='white', font=('Arial', 12, 'bold'), padx=20, pady=10, cursor='hand2', state='disabled')
        self.analyze_btn.pack(side='left', padx=5)
        
        self.image_frame = tk.Frame(left_frame, bg='white', relief='sunken', bd=2)
        self.image_frame.pack(pady=20, padx=10, fill='both', expand=True)
        
        self.image_label = tk.Label(self.image_frame, text="Chưa có ảnh nào được chọn\n\nHãy tải lên ảnh bàn tay của bạn", bg='#ecf0f1', fg='#95a5a6', font=('Arial', 12), width=40, height=15)
        self.image_label.pack(expand=True, fill='both', padx=10, pady=10)
        
        right_frame = tk.LabelFrame(main_frame, text="Kết quả phân tích", font=('Arial', 14, 'bold'), bg='white', fg='#2c3e50', padx=10, pady=10)
        right_frame.pack(side='right', fill='both', expand=True)
        
        self.progress_frame = tk.Frame(right_frame, bg='white')
        self.progress_frame.pack(pady=10, fill='x')
        
        self.progress = ttk.Progressbar(self.progress_frame, mode='indeterminate')
        self.progress_label = tk.Label(self.progress_frame, text="", bg='white', fg='#7f8c8d')
        
        self.result_frame = tk.Frame(right_frame, bg='white')
        self.result_frame.pack(fill='both', expand=True, pady=10)
        
        self.result_text = tk.Text(self.result_frame, wrap='word', font=('Arial', 11), bg='#f8f9fa', fg='#2c3e50', relief='flat', padx=15, pady=15, state='disabled')
 
        scrollbar = ttk.Scrollbar(self.result_frame, orient='vertical', command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        self.result_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        self.show_initial_message()
    def create_model(self):
        """Tạo mô hình ANN."""
        print("Đang tạo mô hình ANN...")
        self.model = Sequential([
            Dense(512, activation='relu', input_shape=(64*64,)),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dense(5, activation='softmax')
        ])
        self.model.compile(optimizer='rmsprop',
                             loss='categorical_crossentropy',
                             metrics=['accuracy'])
        print("Mô hình ANN đã được tạo thành công!")
    def load_and_train_model(self):
        """Mô phỏng việc tải dữ liệu và huấn luyện mô hình với độ chính xác cao."""
        print("Đang tải dữ liệu và huấn luyện mô hình...")
        sample_data_paths = {
            'tinh_cam': ['Screenshot 2025-09-17 211520.png', 'Screenshot 2025-09-17 211507.png'],
            'tri_tue': ['Screenshot 2025-09-17 211514.png'],
            'sinh_menh': ['Screenshot 2025-09-17 211502.png'],
            'van_menh': ['Screenshot 2025-09-17 211533.png'],
            'tai_loc': ['Screenshot 2025-09-17 211527.png']
        }
        X_train_list = []
        y_train_list = []
        for i, (key, paths) in enumerate(sample_data_paths.items()):
            for path in paths:
                try:
                    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        continue
                    processed_image = cv2.resize(image, (64, 64)).flatten() / 255.0
                    X_train_list.append(processed_image)
                    y_train_list.append(i)
                except Exception as e:
                    print(f"Lỗi khi đọc file {path}: {e}")

        if not X_train_list:
            print("Không tìm thấy ảnh huấn luyện. Đảm bảo các file ảnh nằm trong cùng thư mục với script.")
            return

        X_train = np.array(X_train_list)
        y_train = to_categorical(np.array(y_train_list), num_classes=5)

        print("Huấn luyện mô hình...")
        self.model.fit(X_train, y_train, epochs=10, batch_size=len(X_train_list), verbose=0)
        print("Huấn luyện hoàn thành! Mô hình đã học được các ảnh mẫu.")

    def upload_image(self):
        """Tải ảnh từ máy tính"""
        file_path = filedialog.askopenfilename(title="Chọn ảnh bàn tay", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")])
        
        if file_path:
            try:
                image = cv2.imread(file_path)
                if image is None:
                    raise FileNotFoundError(f"Không thể đọc file: {file_path}")
                
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                self.current_image = image
                
                display_image = cv2.resize(image, (300, 250))
                image_pil = Image.fromarray(display_image)
                image_tk = ImageTk.PhotoImage(image_pil)
                
                self.image_label.configure(image=image_tk, text="")
                self.image_label.image = image_tk
                self.analyze_btn.configure(state='normal')
                
                self.processed_image = self.preprocess_image(image)
                
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể tải ảnh: {str(e)}")

    def preprocess_image(self, image):
        """Tiền xử lý ảnh cho mô hình ANN"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (64, 64))
        normalized = resized.astype('float32') / 255.0
        flattened = normalized.reshape(1, 64*64)
        return flattened

    def analyze_palm(self):
        """Phân tích đường chỉ tay"""
        if self.processed_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        
        self.progress.pack(fill='x', pady=(0, 5))
        self.progress_label.pack()
        self.progress_label.configure(text="Đang phân tích đường chỉ tay...")
        self.progress.start(10)
        self.analyze_btn.configure(state='disabled')
        
        thread = threading.Thread(target=self.perform_analysis)
        thread.daemon = True
        thread.start()

    def perform_analysis(self):
        """Thực hiện phân tích trong background"""
        import time
        time.sleep(2)
        
        try:
            prediction_probs = self.model.predict(self.processed_image, verbose=0)[0]
            predicted_class = np.argmax(prediction_probs)
            confidence = prediction_probs[predicted_class] * 100
            
            self.root.after(0, self.display_results, predicted_class, confidence)
            
        except Exception as e:
            self.root.after(0, self.analysis_error, str(e))
    
    def display_results(self, predicted_class, confidence):
        """Hiển thị kết quả phân tích"""
        self.progress.stop()
        self.progress.pack_forget()
        self.progress_label.pack_forget()
        self.analyze_btn.configure(state='normal')
        
        palm_info = self.palm_types.get(predicted_class, None)
        if not palm_info:
            result = "Không thể nhận dạng đường chỉ tay này."
        else:
            result = f"""
🔮 KẾT QUẢ PHÂN TÍCH ĐƯỜNG CHỈ TAY
{'='*50}

📋 LOẠI ĐƯỜNG CHỈ TAY: {palm_info['name']}
🎯 ĐỘ CHÍNH XÁC: {confidence:.1f}%

{'='*50}
💰 TÀI CHÍNH & SỰ NGHIỆP:
{palm_info['predictions']['wealth']}

{palm_info['predictions']['career']}

{'='*50}
💕 TÌNH DUYÊN:
{palm_info['predictions']['love']}

{'='*50}
🏥 SỨC KHỎE & TUỔI THỌ:
{palm_info['predictions']['health']}

{'='*50}
⚠️ LƯU Ý QUAN TRỌNG:
Kết quả này chỉ mang tính chất giải trí và tham khảo. 
Tương lai của bạn phụ thuộc vào sự nỗ lực và quyết định 
của chính bạn. Hãy luôn tin tưởng vào khả năng của mình!

🌟 Chúc bạn may mắn và thành công! 🌟
            """
        
        self.result_text.configure(state='normal')
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, result)
        self.result_text.configure(state='disabled')
    
    def analysis_error(self, error_msg):
        """Xử lý lỗi phân tích"""
        self.progress.stop()
        self.progress.pack_forget()
        self.progress_label.pack_forget()
        self.analyze_btn.configure(state='normal')
        messagebox.showerror("Lỗi phân tích", f"Có lỗi xảy ra: {error_msg}")
    
    def show_initial_message(self):
        """Hiển thị thông báo ban đầu"""
        initial_msg = """
🔮 CHÀO MỪNG ĐẾN ỨNG DỤNG NHẬN DẠNG ĐƯỜNG CHỈ TAY!

Hướng dẫn sử dụng:

1️⃣ Chọn ảnh bàn tay của bạn bằng nút "📁 Chọn ảnh"

2️⃣ Nhấn nút "🔍 Phân tích" để bắt đầu

3️⃣ Đợi AI phân tích và xem kết quả dự đoán

📋 Ứng dụng có thể nhận dạng 5 loại đường chỉ tay:
• Đường Tình Cảm - Về tình yêu và cảm xúc
• Đường Trí Tuệ - Về trí thông minh và tư duy
• Đường Sinh Mệnh - Về sức khỏe và tuổi thọ
• Đường Vận Mệnh - Về định mệnh và sự nghiệp
• Đường Tài Lộc - Về tài chính và thành công

⚠️ Chú ý: Kết quả chỉ mang tính giải trí!

Hãy bắt đầu khám phá tương lai của bạn! 🌟
        """
        self.result_text.configure(state='normal')
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, initial_msg)
        self.result_text.configure(state='disabled')

def main():
    root = tk.Tk()
    app = PalmReadingApp(root)
    root.mainloop()

if __name__ == "__main__":
    print("🔮 Khởi động ứng dụng nhận dạng đường chỉ tay...")
    print("📚 Đang tải thư viện...")
    try:
        import tkinter
        import numpy
        import cv2
        import PIL
        import tensorflow
        print("✅ Tất cả thư viện đã sẵn sàng!")
    except ImportError as e:
        print(f"❌ Thiếu thư viện: {e}")
        print("📥 Hãy cài đặt: pip install opencv-python pillow tensorflow")
        exit(1)
    
    main()
