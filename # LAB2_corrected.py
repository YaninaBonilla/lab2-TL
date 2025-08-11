# LAB2_corrected.py

import os
import shutil
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models, datasets
from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------
# RUTAS - AJUSTAR SI ES NECESARIO
# -----------------------
BASE_DIR = r"C:\Users\Pc\OneDrive\Desktop\labucu\lab2"
INPUT_CSV = os.path.join(BASE_DIR, "Training_set.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "train")  # carpeta con todas las imágenes originales
SPLIT_DIR = os.path.join(BASE_DIR, "train_val_split")  # aquí se crearán train/ y val/
FEATURES_DIR = os.path.join(BASE_DIR, "features")  # aquí se guardan features: features/train/..., features/val/...
RESULTS_CSV = os.path.join(BASE_DIR, "validation_accuracies_summary.csv")
SIMPLECNN_SAVE = os.path.join(BASE_DIR, "best_simplecnn.pth")

# stages
STAGES = [0, 1, 2, 3]
RANDOM_STATE = 42

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Usando dispositivo:", DEVICE)

# -----------------------
# 1) CREAR SPLIT (80/20) Y COPIAR IMÁGENES
# -----------------------
def create_train_val_split(csv_path, images_root, output_base_dir, test_size=0.2, random_state=RANDOM_STATE):
    os.makedirs(output_base_dir, exist_ok=True)
    train_output_dir = os.path.join(output_base_dir, 'train')
    val_output_dir = os.path.join(output_base_dir, 'val')
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(val_output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Normalizar nombres de columnas posibles
    if 'filename' not in df.columns and 'file' in df.columns:
        df = df.rename(columns={'file': 'filename'})
    if 'label' not in df.columns and 'class' in df.columns:
        df = df.rename(columns={'class': 'label'})

    # Chequeo mínimo
    if 'filename' not in df.columns or 'label' not in df.columns:
        raise ValueError("CSV debe contener columnas 'filename' y 'label' (o 'file' y 'class').")

    train_df, val_df = train_test_split(df, test_size=test_size, stratify=df['label'], random_state=random_state)

    def copy_images(df_split, dest_dir):
        for _, row in df_split.iterrows():
            clase = row['label']
            filename = row['filename']
            class_dir = os.path.join(dest_dir, clase)
            os.makedirs(class_dir, exist_ok=True)
            src_path = os.path.join(images_root, filename)
            dst_path = os.path.join(class_dir, filename)
            if os.path.exists(src_path):
                try:
                    shutil.copy2(src_path, dst_path)
                except Exception as e:
                    print(f"Error copiando {src_path} -> {dst_path}: {e}")
            else:
                print(f"⚠️ No se encontró la imagen: {src_path}")

    print("Copiando imágenes de entrenamiento...")
    copy_images(train_df, train_output_dir)
    print("Copiando imágenes de validación...")
    copy_images(val_df, val_output_dir)

    # Guardar CSVs de split
    train_df.to_csv(os.path.join(output_base_dir, 'train_split.csv'), index=False)
    val_df.to_csv(os.path.join(output_base_dir, 'val_split.csv'), index=False)
    print("Split creado en:", output_base_dir)
    return train_output_dir, val_output_dir

# -----------------------
# 2) FEATURE EXTRACTOR (VGG19) - stages after pooling
# -----------------------
class FeatureExtractor:
    def __init__(self, device=DEVICE):
        self.device = device
        self.model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).to(self.device)
        self.model.eval()
        self.max_pooling_indices = [9, 18, 27, 36]

    @torch.no_grad()
    def extract_feature_maps(self, x, stage=3):
        x = x.to(self.device)
        for i, layer in enumerate(self.model.features):
            x = layer(x)
            if i == self.max_pooling_indices[stage]:
                return x.cpu()
        raise ValueError(f"Stage {stage} inválido. Debe estar en {self.max_pooling_indices}.")

def extract_features_from_folder(image_folder, output_base_folder, extractor, preprocess, stages=STAGES, skip_existing=True):
    if not os.path.exists(image_folder):
        raise FileNotFoundError(f"Carpeta de imágenes no encontrada: {image_folder}")

    classes = [d for d in sorted(os.listdir(image_folder)) if os.path.isdir(os.path.join(image_folder, d))]
    if len(classes) == 0:
        raise ValueError(f"No se encontraron subcarpetas de clases en {image_folder}")

    for stage in stages:
        output_folder = os.path.join(output_base_folder, f"stage_{stage}")
        os.makedirs(output_folder, exist_ok=True)
        print(f"\nExtrayendo features para stage {stage} -> {output_folder}")

        for class_name in classes:
            class_dir = os.path.join(image_folder, class_name)
            output_class_dir = os.path.join(output_folder, class_name)
            os.makedirs(output_class_dir, exist_ok=True)

            img_files = [f for f in sorted(os.listdir(class_dir)) if f.lower().endswith(('.jpg','.jpeg','.png'))]
            if skip_existing:
                existing = [f for f in os.listdir(output_class_dir) if f.endswith('.npy')]
                if len(existing) >= len(img_files) and len(img_files) > 0:
                    print(f"  Saltando clase '{class_name}' (ya extraído).")
                    continue

            for img_name in tqdm(img_files, desc=f"Stage {stage} - {class_name}"):
                img_path = os.path.join(class_dir, img_name)
                try:
                    img = Image.open(img_path).convert('RGB')
                except Exception as e:
                    print(f"Error abriendo imagen {img_path}: {e}")
                    continue
                input_tensor = preprocess(img).unsqueeze(0)
                feat = extractor.extract_feature_maps(input_tensor, stage=stage)
                feat_np = feat.squeeze().numpy()
                out_path = os.path.join(output_class_dir, img_name + ".npy")
                np.save(out_path, feat_np)
    print("Extracción de features completada.")

# -----------------------
# 3) FUNCIONES DE CARGA DE FEATURES E IMÁGENES RAW
# -----------------------
def load_features_labels(features_folder):
    if not os.path.exists(features_folder):
        raise FileNotFoundError(f"No existe carpeta de features: {features_folder}")
    X = []
    y = []
    classes = [d for d in sorted(os.listdir(features_folder)) if os.path.isdir(os.path.join(features_folder, d))]
    for class_name in classes:
        class_dir = os.path.join(features_folder, class_name)
        for fname in sorted(os.listdir(class_dir)):
            if not fname.endswith('.npy'):
                continue
            arr = np.load(os.path.join(class_dir, fname))
            X.append(arr.flatten())
            y.append(class_name)
    if len(X) == 0:
        raise ValueError(f"No se encontraron archivos .npy en {features_folder}")
    return np.array(X), np.array(y)

def load_raw_images_features_labels(image_folder, preprocess):
    if not os.path.exists(image_folder):
        raise FileNotFoundError(f"No existe carpeta de imágenes: {image_folder}")
    X = []
    y = []
    classes = [d for d in sorted(os.listdir(image_folder)) if os.path.isdir(os.path.join(image_folder, d))]
    for class_name in classes:
        class_dir = os.path.join(image_folder, class_name)
        for fname in sorted(os.listdir(class_dir)):
            if not fname.lower().endswith(('.jpg','.jpeg','.png')):
                continue
            img_path = os.path.join(class_dir, fname)
            try:
                img = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f"Error abriendo {img_path}: {e}")
                continue
            t = preprocess(img)
            X.append(t.numpy().flatten())
            y.append(class_name)
    if len(X) == 0:
        raise ValueError(f"No se cargaron imágenes desde {image_folder}")
    return np.array(X), np.array(y)

# -----------------------
# 4) SIMPLECNN (baseline)
# -----------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        # 224 -> /2 /2 /2 -> 28
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*28*28, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

def train_simple_cnn(train_dir, val_dir, epochs=10, batch_size=32, lr=1e-3):
    transform_train = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    transform_val = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=transform_train)
    val_ds = datasets.ImageFolder(val_dir, transform=transform_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    num_classes = len(train_ds.classes)
    model = SimpleCNN(num_classes)
    model.fc_layers[-1] = nn.Linear(256, num_classes)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in tqdm(train_loader, desc=f"SimpleCNN Epoch {epoch+1}/{epochs}"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1} train loss: {running_loss/len(train_loader):.4f}")

        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct/total
        print(f"Epoch {epoch+1} val acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SIMPLECNN_SAVE)
    print("Mejor SimpleCNN val acc:", best_val_acc)
    return best_val_acc

# -----------------------
# 5) MAIN: ejecuta todo (split, extracción, entrenamiento)
# -----------------------
def main():
    print("1) Creando split train/val (si ya existe, se sobrescribe/copía)...")
    train_split_dir, val_split_dir = create_train_val_split(INPUT_CSV, IMAGES_DIR, SPLIT_DIR)

    preprocess = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    extractor = FeatureExtractor(device=DEVICE)

    print("\n2) Extrayendo features TRAIN...")
    extract_features_from_folder(train_split_dir, os.path.join(FEATURES_DIR, "train"), extractor, preprocess, stages=STAGES, skip_existing=True)

    print("\n2) Extrayendo features VAL...")
    extract_features_from_folder(val_split_dir, os.path.join(FEATURES_DIR, "val"), extractor, preprocess, stages=STAGES, skip_existing=True)

    results = {}
    print("\n3) Entrenando modelos clásicos por EACH STAGE...")
    for stage in STAGES:
        print(f"\n--- Stage {stage} ---")
        train_feats = os.path.join(FEATURES_DIR, "train", f"stage_{stage}")
        val_feats = os.path.join(FEATURES_DIR, "val", f"stage_{stage}")

        if not os.path.exists(train_feats):
            print(f"ERROR: no existe {train_feats}. Asegurate de que se extrajeron features.")
            continue
        if not os.path.exists(val_feats):
            print(f"ERROR: no existe {val_feats}. Asegurate de que se extrajeron features.")
            continue

        X_train, y_train = load_features_labels(train_feats)
        X_val, y_val = load_features_labels(val_feats)

        le = LabelEncoder()
        le.fit(np.concatenate([y_train, y_val]))
        y_train_enc = le.transform(y_train)
        y_val_enc = le.transform(y_val)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        models_dict = {
            # "SVM": SVC(kernel='linear'),  # PROBLEMAS CON MEMORIA!!
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "RF": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
        }

        for name, clf in models_dict.items():
            print(f"Entrenando {name} (Stage {stage})...")
            clf.fit(X_train_s, y_train_enc)
            y_pred = clf.predict(X_val_s)
            acc = accuracy_score(y_val_enc, y_pred)
            print(f"  {name} acc: {acc:.4f}")
            results[f"{name}-TL_stage_{stage}"] = acc

    print("\n4) Baseline: imagen aplanada (sin normalización) -> entrenamiento RandomForest")
    preprocess_raw_no_norm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    Xtr_raw, ytr_raw = load_raw_images_features_labels(train_split_dir, preprocess_raw_no_norm)
    Xval_raw, yval_raw = load_raw_images_features_labels(val_split_dir, preprocess_raw_no_norm)
    le_raw = LabelEncoder()
    le_raw.fit(np.concatenate([ytr_raw, yval_raw]))
    ytr_enc = le_raw.transform(ytr_raw)
    yval_enc = le_raw.transform(yval_raw)
    scaler_raw = StandardScaler()
    Xtr_raw_s = scaler_raw.fit_transform(Xtr_raw)
    Xval_raw_s = scaler_raw.transform(Xval_raw)
    rf_raw = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    print("  Entrenando RandomForest baseline (raw)...")
    rf_raw.fit(Xtr_raw_s, ytr_enc)
    ypred_raw = rf_raw.predict(Xval_raw_s)
    acc_raw = accuracy_score(yval_enc, ypred_raw)
    print(f"Baseline raw RandomForest accuracy: {acc_raw:.4f}")
    results['Baseline_raw_RF'] = acc_raw

    print("\n5) Entrenando SimpleCNN (desde cero) - puede tardar mucho en CPU")
    best_cnn_acc = train_simple_cnn(train_split_dir, val_split_dir, epochs=10, batch_size=32, lr=1e-3)
    results['SimpleCNN'] = best_cnn_acc

    df_res = pd.DataFrame.from_dict(results, orient='index', columns=['Validation Accuracy'])
    df_res.to_csv(RESULTS_CSV)
    print(f"\nResultados guardados en {RESULTS_CSV}")
    print(df_res)

if __name__ == "__main__":
    main()

# =========================
# TESTEO, NO SE PUEDE APLICAR POR FALTA DE ETIQUETAS
# =========================


import os
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.applications import VGG16
from sklearn.metrics import accuracy_score

# =========================
# CONFIGURACIÓN
# =========================
test_csv = r"C:\Users\Pc\OneDrive\Desktop\labucu\lab2\test\Testing_set.csv"
test_dir = r"C:\Users\Pc\OneDrive\Desktop\labucu\lab2\test"
models_dir = r"C:\Users\Pc\OneDrive\Desktop\labucu\lab2\models"
img_size = (224, 224)
batch_size = 32

# =========================
# CARGA CSV Y PREPARA DATAFRAME
# =========================
test_df = pd.read_csv(test_csv)

# Ajustar ruta completa de imágenes
test_df['filename'] = test_df['filename'].apply(lambda x: os.path.join(test_dir, x))

# =========================
# GENERADOR DE DATOS
# =========================
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='filename',
    y_col='label',  # Cambiar si el CSV tiene otro nombre para la etiqueta
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# =========================
# FUNCIÓN DE EXTRACCIÓN DE FEATURES
# =========================
def extract_features(generator, stage):
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    if stage == 0:
        output_layer = base_model.get_layer('block1_pool').output
    elif stage == 1:
        output_layer = base_model.get_layer('block2_pool').output
    elif stage == 2:
        output_layer = base_model.get_layer('block3_pool').output
    elif stage == 3:
        output_layer = base_model.get_layer('block4_pool').output
    else:
        raise ValueError("Stage debe ser 0, 1, 2 o 3")
    
    feature_extractor = Model(inputs=base_model.input, outputs=output_layer)
    features = feature_extractor.predict(generator, verbose=1)
    return features.reshape((features.shape[0], -1))

# =========================
# EVALUAR MODELOS CLÁSICOS POR STAGE
# =========================
y_test = test_generator.classes

for stage in range(4):
    print(f"\n--- Stage {stage} ---")
    
    # Extraer features del test
    X_test_stage = extract_features(test_generator, stage)
    
    # Rutas de modelos entrenados
    knn_path = os.path.join(models_dir, f"KNN-TL_stage_{stage}.pkl")
    rf_path = os.path.join(models_dir, f"RF-TL_stage_{stage}.pkl")
    
    if os.path.exists(knn_path):
        knn_model = joblib.load(knn_path)
        y_pred_knn = knn_model.predict(X_test_stage)
        print(f"KNN (Stage {stage}) test acc: {accuracy_score(y_test, y_pred_knn):.4f}")
    
    if os.path.exists(rf_path):
        rf_model = joblib.load(rf_path)
        y_pred_rf = rf_model.predict(X_test_stage)
        print(f"RF (Stage {stage}) test acc: {accuracy_score(y_test, y_pred_rf):.4f}")

# =========================
# EVALUAR BASELINE (RAW)
# =========================
baseline_path = os.path.join(models_dir, "Baseline_raw_RF.pkl")
if os.path.exists(baseline_path):
    raw_datagen = ImageDataGenerator()
    raw_generator = raw_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='filename',
        y_col='label',
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    X_test_raw = []
    for batch, _ in raw_generator:
        X_test_raw.append(batch.reshape(batch.shape[0], -1))
        if len(X_test_raw) * batch_size >= raw_generator.n:
            break
    X_test_raw = np.vstack(X_test_raw)
    
    baseline_model = joblib.load(baseline_path)
    y_pred_baseline = baseline_model.predict(X_test_raw)
    print(f"\nBaseline_raw_RF test acc: {accuracy_score(y_test, y_pred_baseline):.4f}")

# =========================
# EVALUAR SimpleCNN
# =========================
cnn_path = os.path.join(models_dir, "SimpleCNN_best.h5")
if os.path.exists(cnn_path):
    cnn_model = load_model(cnn_path)
    loss, acc = cnn_model.evaluate(test_generator, verbose=1)
    print(f"\nSimpleCNN test acc: {acc:.4f}")
