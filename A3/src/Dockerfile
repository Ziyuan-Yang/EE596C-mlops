# 
FROM python:3.10

# 
WORKDIR /usr/src

# 
COPY requirements.txt .

# 
RUN pip install --no-cache-dir -r requirements.txt

# 
COPY . .

#
EXPOSE 8000

#
RUN python train_model.py

# 
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]