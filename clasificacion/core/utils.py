import random
import numpy as np
import torch
import os
from sklearn.metrics import confusion_matrix

def set_seed(seed):
    """Fija la semilla de random, numpy y torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[Info] Semilla: {seed}")

class EarlyStopping:
    """Corta el entrenamiento si la pérdida de validación no mejora en `patience` épocas."""
    def __init__(self, patience=5, delta=0, path='checkpoint.pth', verbose=False):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping: {self.counter} de {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Guarda el modelo cuando baja la pérdida de validación.'''
        if self.verbose:
            print(f'La pérdida de validación bajó ({self.val_loss_min:.6f} -> {val_loss:.6f}); se guarda el modelo.')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

def save_plots(train_losses, val_losses, train_accs, val_accs, save_dir):
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Entrenamiento')
    plt.plot(epochs, val_losses, label='Validación')
    plt.title('Pérdida')
    plt.xlabel('Época')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, label='Entrenamiento')
    plt.plot(epochs, val_accs, label='Validación')
    plt.title('Exactitud')
    plt.xlabel('Época')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'))
    plt.close()

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    # normalizada por fila (recall de cada clase en la diagonal)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('Clase verdadera')
    plt.xlabel('Clase predicha')
    plt.title('Matriz de confusión normalizada')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def calculate_pollen_size(image_path, pixels_to_um):
    """
    Diámetro aproximado del grano en µm, medido sobre el recorte.

    Se usa sólo cuando no hay CSV de metadatos. El recorte ya está reescalado,
    así que el valor no conserva la escala física.
    """
    import cv2
    import numpy as np

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0

    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # Otsu, invirtiendo si el fondo es claro para que el grano quede en blanco.
    # El fondo se estima con las esquinas.
    h, w = img.shape
    corners = np.concatenate([img[0:10, 0:10].flatten(), img[0:10, w-10:w].flatten(), 
                              img[h-10:h, 0:10].flatten(), img[h-10:h, w-10:w].flatten()])
    bg_mean = np.mean(corners)
    
    if bg_mean > 127:
        # fondo claro (campo claro)
        thresh_type = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    else:
        # fondo oscuro
        thresh_type = cv2.THRESH_BINARY + cv2.THRESH_OTSU
        
    _, thresh = cv2.threshold(blurred, 0, 255, thresh_type)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return 0.0

    # el contorno más grande es el grano
    c = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(c)
    if area == 0:
        return 0.0
    diameter_px = np.sqrt(4 * area / np.pi)

    # se usa el diámetro del círculo mínimo que encierra el contorno
    ((x, y), radius) = cv2.minEnclosingCircle(c)
    diameter_px_circle = radius * 2

    diameter_um = diameter_px_circle * pixels_to_um
    
    return diameter_um
