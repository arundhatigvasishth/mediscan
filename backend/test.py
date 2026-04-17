from model import load_model, predict
import os

model = load_model()

image_folder = 'data/sample/images'
first_image = os.listdir(image_folder)[0]
image_path = os.path.join(image_folder, first_image)

with open(image_path, 'rb') as f:
    image_bytes = f.read()

results = predict(image_bytes, model)
print('Results:')
for r in results:
    print(r['condition'], ':', r['confidence'], '%')