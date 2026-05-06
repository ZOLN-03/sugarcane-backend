import httpx, base64

with open("any_leaf.jpg", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

r = httpx.post(
    "https://classify.roboflow.com/sugarcane-computer-vision-model/1",
    params={"api_key": "esH9Drt4AHz9eDqrmoyS"},
    content=img_b64,
    headers={"Content-Type": "application/x-www-form-urlencoded"}
)
print(r.json())