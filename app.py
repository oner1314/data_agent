import math
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI


# 1. 创建 FastAPI 应用
app = FastAPI(title="RAG 养老监测异常分析助手")


# 2. 定义用户请求格式
class SensorRequest(BaseModel):
    temperature: float
    humidity: float
    co2: float
    water_usage: float
    time_period: str


# 3. 知识库：异常判断规则
knowledge_base = [
    "如果老人连续 8 小时没有用水记录，可能存在异常风险。",
    "如果室内温度超过 35℃，需要进行高温预警。",
    "如果室内湿度长期高于 85%，可能存在环境异常。",
    "如果老人夜间频繁用水，可能需要关注身体状态。",
    "如果室内二氧化碳浓度超过 50%，需要进行预警。"
]

def build_question_from_sensor_data(data: SensorRequest):
    question = f"""
当前房间传感器数据如下：
温度：{data.temperature}℃
湿度：{data.humidity}%
二氧化碳浓度：{data.co2} ppm
用水量：{data.water_usage} L
时间段：{data.time_period}

请根据养老监测规则判断当前状态是否异常，并说明原因、风险等级和建议措施。
"""
    return question


# 4. 简化版词表：用来把文本转成向量
vocab = [
    "老人", "用水", "温度", "湿度", "夜间",
    "二氧化碳", "浓度", "高温", "预警", "风险"
]


def text_to_vector(text: str):
    """
    简化版 embedding：
    如果文本中包含某个关键词，就记为 1，否则记为 0。
    """
    vector = []

    for word in vocab:
        if word in text:
            vector.append(1)
        else:
            vector.append(0)

    return vector


def cosine_similarity(vec1, vec2):
    """
    计算两个向量的余弦相似度。
    分数越高，说明两个文本越相关。
    """
    dot = 0
    norm1 = 0
    norm2 = 0

    for a, b in zip(vec1, vec2):
        dot += a * b
        norm1 += a * a
        norm2 += b * b

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot / (math.sqrt(norm1) * math.sqrt(norm2))


# 5. 提前把知识库规则转成向量
rule_vectors = []

for rule in knowledge_base:
    vector = text_to_vector(rule)
    rule_vectors.append((rule, vector))


def retrieve(question: str, top_k: int = 2, threshold: float = 0.2):
    """
    根据用户问题，从知识库中检索最相关的规则。
    top_k：最多返回几条规则
    threshold：相似度低于这个值就不要
    """
    question_vector = text_to_vector(question)

    results = []

    for rule, rule_vector in rule_vectors:
        score = cosine_similarity(question_vector, rule_vector)
        results.append((score, rule))

    results = sorted(results, key=lambda x: x[0], reverse=True)

    filtered_results = []

    for score, rule in results:
        if score >= threshold:
            filtered_results.append((score, rule))

    return filtered_results[:top_k]



def build_prompt(question: str, retrieved_rules):
    """
    把检索到的规则和用户问题拼成 Prompt。
    """
    context = ""

    for i, (score, rule) in enumerate(retrieved_rules, start=1):
        context += f"规则{i}：{rule}\n"

    prompt = f"""
你是一名物联网养老监测系统的数据分析助手。

请严格根据下面的规则回答问题，不要脱离规则随意猜测。

相关规则：
{context}

用户问题：
{question}

请按以下格式回答：
1. 是否异常：
2. 判断依据：
3. 风险等级：
4. 建议措施：
"""
    return prompt

client = OpenAI()


def call_llm(prompt: str):
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )
    return response.output_text


def rag_answer(question: str):
    """
    完整 RAG 流程：
    1. 检索规则
    2. 构造 Prompt
    3. 生成回答
    """
    retrieved_rules = retrieve(question, top_k=2, threshold=0.2)

    if not retrieved_rules:
        return {
            "question": question,
            "matched_rules": [],
            "prompt": "",
            "answer": "知识库中没有找到与该问题相关的规则，无法基于现有规则进行判断。"
        }

    prompt = build_prompt(question, retrieved_rules)
    answer = call_llm(prompt)
    matched_rules = []

    for score, rule in retrieved_rules:
        matched_rules.append({
            "score": round(score, 4),
            "rule": rule
        })

    return {
        "question": question,
        "matched_rules": matched_rules,
        "prompt": prompt,
        "answer": answer
    }


@app.get("/")
def home():
    return {
        "message": "RAG 养老监测异常分析助手已启动",
        "usage": "请访问 /docs 测试 /analyze 接口"
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(request: SensorRequest):
    question = build_question_from_sensor_data(request)
    result = rag_answer(question)
    return result