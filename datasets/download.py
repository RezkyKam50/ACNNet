import gdown, os

if not os.path.isfile('sen1floods11_v1.1.tar.gz'):
    gdown.download("https://drive.google.com/uc?id=1lRw3X7oFNq_WyzBO6uyUJijyTuYm23VS", output="./datasets/sen1floods11_v1.1.tar.gz")