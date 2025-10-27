from main import app
from fastapi.testclient import TestClient

client = TestClient(app)

# normal
test_1 = {
  "crim": 0.1,
  "zn": 0.0,
  "indus": 11,
  "chas": 1.0,
  "nox": 0.5,
  "rm": 6,
  "age": 80,
  "dis": 2.5,
  "rad": 1.0,
  "tax": 250,
  "ptratio": 21,
  "b":400,
  "lstat": 8}

# lack feature
test_2 = {
  "zn": 0.0,
  "indus": 11,
  "chas": 1.0,
  "nox": 0.5,
  "rm": 6,
  "age": 80,
  "dis": 2.5,
  "rad": 1.0,
  "tax": 250,
  "ptratio": 21,
  "b":400,
  "lstat": 8}

# type error
test_3 = {
  "crim": 0.1,
  "zn": 0.0,
  "indus": "eleven",
  "chas": 1.0,
  "nox": 0.5,
  "rm": 6,
  "age": 80,
  "dis": 2.5,
  "rad": 1.0,
  "tax": 250,
  "ptratio": 21,
  "b":400,
  "lstat": 8}

# bound error
test_4 = {
  "crim": 0.1,
  "zn": 0.0,
  "indus": 11,
  "chas": 1.0,
  "nox": 0.5,
  "rm": 6,
  "age": 110,
  "dis": 2.5,
  "rad": 1.0,
  "tax": 250,
  "ptratio": 21,
  "b":400,
  "lstat": 8}

# normal
def test_predict_normal():
    response = client.post(
        "/predict",
        json=test_1)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] == 26.462151271679705

# lack feature
def test_predict_lack_feature():
    response = client.post(
        "/predict",
        json=test_2)
    data = response.json()
    assert data["detail"][0]["type"] == "missing"

# type error 
def test_predict_type_error():
    response = client.post(
        "/predict",
        json=test_3)
    data = response.json()
    assert data["detail"][0]["type"] == "float_parsing"

# bound error
def test_predict_bound_error():
    response = client.post(
        "/predict",
        json=test_4)
    data = response.json()
    assert data["detail"][0]["type"] == "less_than_equal"