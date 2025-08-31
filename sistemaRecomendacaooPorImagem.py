
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import requests
from io import BytesIO

# Função para carregar e pré-processar a imagem
def load_and_preprocess_image(image_path_or_url):
    # Transformações para pré-processamento (baseado no ImageNet)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Carregar a imagem (suporta path local ou URL)
    if image_path_or_url.startswith('http'):
        response = requests.get(image_path_or_url)
        img = Image.open(BytesIO(response.content))
    else:
        img = Image.open(image_path_or_url)
    
    img = transform(img)
    img = img.unsqueeze(0)  # Adicionar dimensão de batch
    return img

# Função para classificar a imagem usando um modelo pré-treinado
def classify_image(image_tensor, model, class_names):
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        predicted_class = class_names[predicted.item()]
    return predicted_class

# Função para sugerir sites fictícios baseados na classe detectada
def suggest_sites(predicted_class):
    # Sites fictícios para diferentes objetos
    sites = {
        'clock': ['www.relogiosficticios.com', 'www.horariosimaginarios.net', 'www.tempofake.shop'],
        'car': ['www.carrosfalsos.com', 'www.autosimaginarios.net', 'www.veiculosfake.shop'],
        'dog': ['www.caesficticios.com', 'www.animaisimaginarios.net', 'www.petsfake.shop'],
        # Adicione mais classes conforme necessário
    }
    return sites.get(predicted_class.lower(), ['Nenhum site sugerido para esta classe.'])

# Carregar modelo pré-treinado (ex: ResNet18 treinado no ImageNet)
model = models.resnet18(pretrained=True)

# Carregar nomes das classes do ImageNet (você precisaria baixar ou ter um arquivo com as labels)
# Para simplicidade, assumimos um dicionário parcial; na prática, use o arquivo completo de labels
class_names = [...]  # Substitua por uma lista completa de 1000 classes do ImageNet
# Exemplo parcial:
class_names = [..., 'clock', ...]  # Índices correspondem às classes

# Exemplo de uso
if __name__ == "__main__":
    # Substitua pela URL ou path da imagem (exemplo hipotético de um relógio)
    image_path = "https://exemplo.com/imagem_relogio.jpg"  # Ou path local: "caminho/para/imagem.jpg"
    
    image_tensor = load_and_preprocess_image(image_path)
    predicted_class = classify_image(image_tensor, model, class_names)
    
    print(f"O objeto detectado na imagem é: {predicted_class}")
    
    sites = suggest_sites(predicted_class)
    print("Sites que vendem modelos semelhantes (fictícios):")
    for site in sites:
        print(f"- {site}")