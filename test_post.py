import urllib.request, json
req = urllib.request.Request('http://127.0.0.1:8000/jobs/', data=b'{"model_template":"classification","dataset_id":"ds-1","batch_size":32,"epochs":10,"learning_rate":0.001,"optimizer":"adam","scheduler":"","early_stopping":true}', headers={'Content-Type': 'application/json', 'Authorization': 'Bearer dev-stub-token'}, method='POST')
try:
    print(urllib.request.urlopen(req).read().decode())
except Exception as e:
    print("Error:", e)
