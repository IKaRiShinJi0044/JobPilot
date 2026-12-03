import requests

response = requests.get(
    "https://httpbin.org/get",
    timeout=10
)

print("状态码:", response.status_code)
print("返回内容:", response.json())