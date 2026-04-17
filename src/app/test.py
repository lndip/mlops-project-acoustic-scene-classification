# -*- coding: utf-8 -*-
""" """

__all__ = []
__author__ = "Diep Luong"


import requests
from pathlib import Path

url = "http://localhost:9696/predict"

test_audio = Path("data/local/audio/airport-barcelona-0-0-a.wav")
files = {"file": open(test_audio, "rb")}
response = requests.post(url, files=files)
print("Response:", response.json())


# EOF
