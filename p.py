import cv2
import numpy as np
from skimage.feature import hog
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import joblib
# تابع استخراج ویژگی HOG
def extract_hog_features(image):
    return hog(image, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), visualize=False)

# تابع خواندن تصاویر از پوشه و تغییر اندازه آنها
def load_images_from_folder(folder):
    images = []
    for filename in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, filename))
        if img is not None:
            e = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray_img = cv2.Canny(e,  150, 350)
            resized_img = cv2.resize(gray_img, (100, 40))     # تغییر اندازه به 100x40
            images.append(resized_img)
    return images

# مسیر داده‌های پلاک‌ها و غیرپلاک‌ها
plate_path = 'C:\\Users\\\\Desktop\\p'  # مسیر پلاک‌ها
non_plate_path = 'C:\\Users\\\\Desktop\\s'  # مسیر غیرپلاک‌ها

# خواندن داده‌های پلاک و غیرپلاک
plate_images = load_images_from_folder(plate_path)
non_plate_images = load_images_from_folder(non_plate_path)

# استخراج ویژگی‌ها
X_plate = np.array([extract_hog_features(img) for img in plate_images])
X_non_plate = np.array([extract_hog_features(img) for img in non_plate_images])

# ترکیب داده‌ها و برچسب‌گذاری
X = np.vstack((X_plate, X_non_plate))
y = np.array([1] * len(plate_images) + [0] * len(non_plate_images))

# تقسیم داده‌ها به آموزش و تست
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# ساخت مدل SVM
model = svm.SVC(kernel='rbf')  # فعال‌سازی احتمال

# آموزش مدل
model.fit(X_train, y_train)

# ارزیابی مدل
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Test accuracy: {accuracy * 100:.2f}%')
# ذخیره مدل پس از آموزشپردازش تصویر برای تشخیص پلاک


image=cv2.imread('280x280.jpg')
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # تبدیل تصویر به خاکستری
# تشخیص لبه‌ها با استفاده از Canny edge detection
edges = cv2.Canny(gray_image, 150, 350)
# پیدا کردن کانتورها
contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
detected = False
# پردازش هر کانتور برای بررسی اینکه آیا یک پلاک است یا خیر
for contour in contours:
    # رسم مستطیل دور هر کانتور
    x, y, w, h = cv2.boundingRect(contour)
    # فیلتر کردن کانتورهای خیلی کوچک یا خیلی بزرگ
    if 30 <= w <= 200 and 10 <= h <= 100 and 2 <= w / h <= 5:
        roi = gray_image[y:y + h, x:x + w]
        resized_roi = cv2.resize(roi, (100, 40))
        # استخراج ویژگی HOG از ناحیه مورد نظر
        hog_features = extract_hog_features(resized_roi).reshape(1, -1)
        prediction = model.predict(hog_features)
        if prediction[0] == 1:
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 5)
                detected = True
# نمایش تصویر و نتیجه
label = "Detected" if detected else "No Detected"
cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
cv2.imshow('Image', image)
# خروج با کلید 'q'
# منتظر کلید "q" برای بستن پنجره
if cv2.waitKey(0) & 0xFF == ord('q'):
    cv2.destroyAllWindows()