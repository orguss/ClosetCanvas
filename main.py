from fastapi import FastAPI

app = FastAPI()

@app.get("/health")
async def health():
    return "chilling"

@app.get("/")
async def main():
    print("Hello from closetcanvas!")

@app.get("/size")
async def size_extractor():
    return "size"

if __name__ == "__main__":
    main()
