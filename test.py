#1 БЛОК - БИБЛИОТЕКИ
import cv2
import numpy as np
import mediapipe as mp
import os

#2 БЛОК -  НАСТРОЙКИ

TARGET_SIZE = 256
EYE_DIST_REF = 80

#3 БЛОК - VIOLA-JONES

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

#4 БЛОК - MEDIAPIPE

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

#5 БЛОК - 68 ТОЧЕК

IDX = [
    # jaw 
    234, 93, 132, 58, 172, 136, 150, 149, 176,
    148, 152, 377, 400, 378, 379, 365, 397, 199,  

    # eyes 
    33, 160, 158, 133, 153, 144,
    263, 387, 385, 362, 380, 373,

    # eyebrows 
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300, 9,

    # nose 
    1, 2, 98, 327, 168, 197, 5, 4,
    195, 6, 0, 168,

    # mouth 
    61, 291, 78, 308, 13, 14, 17, 18,
    82, 87, 312, 317, 291, 61,
    95, 88, 178, 87, 152

]

#6 БЛОК - PROCRUSTES

def procrustes(X):
    X = X - np.mean(X, axis=0)
    norm = np.linalg.norm(X)
    return X / norm if norm > 0 else X

#7 БЛОК - НОРМАЛИЗАЦИЯ ЛИЦА

def normalize_face(pts):

    left_eye = pts[0]
    right_eye = pts[1]

    c = np.mean(pts, axis=0)

    d = right_eye - left_eye
    alpha = np.arctan2(d[1], d[0])

    cos_a = np.cos(-alpha)
    sin_a = np.sin(-alpha)

    R = np.array([
        [cos_a, -sin_a],
        [sin_a,  cos_a]
    ])

    pts_rot = (pts - c) @ R.T + c

    dist = np.linalg.norm(pts_rot[1] - pts_rot[0])
    s = EYE_DIST_REF / (dist + 1e-6)

    pts_scaled = (pts_rot - c) * s + c

    return pts_scaled

#8 БЛОК - ЛИЦЕВЫЕ ТОЧКИ

def get_landmarks(path):
    img = cv2.imread(path)
    if img is None:
        return None, None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return None, None, None

    x, y, w, h = faces[0]

    pad_x = int(w * 0.3)
    pad_y_top = int(h * 0.4)
    pad_y_bottom = int(h * 0.5)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y_top)
    x2 = min(img.shape[1], x + w + pad_x)
    y2 = min(img.shape[0], y + h + pad_y_bottom)

    face = img[y1:y2, x1:x2]

    face = cv2.resize(face, (TARGET_SIZE, TARGET_SIZE))

    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)

    if not res.multi_face_landmarks:
        return None, None, None

    lm = res.multi_face_landmarks[0].landmark

    pts = []
    for i in IDX:
        p = lm[i]
        pts.append([p.x * TARGET_SIZE, p.y * TARGET_SIZE])

    pts = np.array(pts)

    pts_draw = pts.copy()


    # НОРМАЛИЗАЦИЯ
    
    pts_norm = normalize_face(pts)
    pts_aligned = procrustes(pts_norm)

    return pts_draw, pts_aligned, face

#9 БЛОК - DISTANCE MATRIX

def distance_matrix(pts):
    D = []
    for i in range(len(pts)):
        for j in range(i+1, len(pts)):
            D.append(np.linalg.norm(pts[i] - pts[j]))
    return np.array(D)

#10 БЛОК - Z-SCORE

class ZModel:
    def fit(self, X):
        self.mu = np.mean(X, axis=0)
        self.sigma = np.std(X, axis=0) + 1e-6

    def transform(self, x):
        return np.abs((x - self.mu) / self.sigma)

#11 БЛОК - СИГМОИДА

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

#12 БЛОК - ЗАГРУЗКА DATASET-А

def load_dataset(real, fake):
    X, y = [], []

    for folder, label in [(real, 0), (fake, 1)]:
        for f in os.listdir(folder):
            path = os.path.join(folder, f)

            pts_draw, pts_align, _ = get_landmarks(path)
            if pts_draw is None:
                continue

            D = distance_matrix(pts_align)
            X.append(D)
            y.append(label)

    return np.array(X), np.array(y)

#13 БЛОК - ОБУЧЕНИЕ МОДЕЛИ 

print("Обучение...")

X, y = load_dataset("dataset/real", "dataset/fake")

if len(X) == 0:
    print("Нет данных")
    exit()

z_model = ZModel()
z_model.fit(X[y == 0])

Xz = np.array([z_model.transform(x) for x in X])

w = np.random.randn(Xz.shape[1])
b = 0.0
lr = 0.01

for epoch in range(30):
    for i in range(len(Xz)):
        z = np.dot(w, Xz[i]) + b
        p = sigmoid(z)

        error = p - y[i]

        w -= lr * error * Xz[i]
        b -= lr * error

print("Обучение завершено")

#14 БЛОК - ТЕСТИРОВАНИЕ

pts_draw, pts_align, img = get_landmarks("test_face.jpg")

if pts_draw is None:
    print("Лицо не найдено")
    exit()

D = distance_matrix(pts_align)
Z = z_model.transform(D)

z = np.dot(w, Z) + b
prob = sigmoid(z)

label = "FAKE" if prob > 0.5 else "REAL"

print(f"Вероятность FAKE: {prob:.3f}")
print(f"Вероятность REAL: {1-prob:.3f}")

#15 БЛОК - ВИЗУАЛИЗАЦИЯ

img = cv2.resize(img, (512, 512))
scale = 512 / TARGET_SIZE
pts_draw *= scale

for (x, y) in pts_draw:
    cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)

cv2.rectangle(img, (10, 10), (220, 100), (0, 0, 0), -1)
cv2.rectangle(img, (10, 10), (220, 100),
              (0, 0, 255) if label == "FAKE" else (0, 255, 0), 2)

cv2.putText(img, label, (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 0, 255) if label == "FAKE" else (0, 255, 0), 2)

cv2.putText(img, f"Fake: {prob:.2f}", (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 255), 2)

cv2.imshow("DeepFake Detector", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
