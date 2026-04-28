import os
import re
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI代码批改API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

class CodeReviewRequest(BaseModel):
    code: str
    language: Optional[str] = "python"
    problem: Optional[str] = ""

class CodeReviewResponse(BaseModel):
    score: int
    summary: str
    suggestions: list
    corrected_code: Optional[str] = None

def build_review_prompt(code: str, language: str, problem: str) -> str:
    return f"""你是一位资深{language}编程教师。学生需要完成以下题目：

【题目要求】
{problem if problem else "未提供具体题目，请仅从代码风格、可读性、效率方面评价"}

【学生代码】
```
{code}
```

请按以下步骤批改：
1. 首先判断代码是否正确实现了题目要求的所有功能点（如果题目缺失，则跳过此条）
2. 如果提供了题目但代码实现错误，明确指出与题目的偏差
3. 检查代码风格、命名规范、注释
4. 评估时间和空间复杂度是否满足题目限制（如有）
5. 综合给出评分（0-100分）和改进建议

返回JSON格式：
{{
  "score": 整数,
  "summary": "一句话总结",
  "suggestions": ["具体建议1", "建议2", ...],
  "corrected_code": "优化后的代码"
}}
"""

@app.post("/review", response_model=CodeReviewResponse)
async def review_code(request: CodeReviewRequest):
    try:
        prompt = build_review_prompt(request.code, request.language, request.problem)
        async with httpx.AsyncClient(timeout=120.0) as client:   # 增加超时到120秒
            response = await client.post(
                DEEPSEEK_API_URL,
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "system", "content": "你是一个代码批改助手，只返回JSON格式结果。"},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 800       # 减少token数，加快响应
                }
            )
            response.raise_for_status()
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                review_data = json.loads(json_match.group())
            else:
                review_data = json.loads(content)

            # 自动修复被截断的 #include
            original_code = request.code
            if "corrected_code" in review_data and review_data["corrected_code"]:
                corrected = review_data["corrected_code"]
                if corrected.strip().startswith('#include') and ('<' not in corrected and '"' not in corrected):
                    match = re.search(r'#include\s*[<"][^>"]+[>"]', original_code)
                    if match:
                        full_include = match.group(0)
                        corrected = re.sub(r'#include\s*;?', full_include, corrected, count=1)
                        review_data["corrected_code"] = corrected

            return CodeReviewResponse(**review_data)

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="API调用超时")
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

@app.post("/upload")
async def upload_code(file: UploadFile = File(...)):
    if not file.filename.endswith(('.py', '.js', '.java', '.cpp', '.c')):
        raise HTTPException(status_code=400, detail="仅支持代码文件")
    content = await file.read()
    code = content.decode('utf-8')
    return {"filename": file.filename, "code": code}

@app.get("/")
async def root():
    return {"message": "AI代码批改API服务已启动", "version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
