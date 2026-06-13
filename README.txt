# 基于 FastAPI 与 RAG 的养老监测异常分析助手

## 项目背景
面向居家养老监测场景，系统需要根据温湿度、二氧化碳浓度、用水量等传感器数据判断老人居家状态是否异常，并给出风险等级和处理建议。

## 技术栈
Python、FastAPI、Pydantic、RAG、Prompt、规则判断、传感器数据分析

## 核心功能
1. 接收结构化传感器数据
2. 根据规则阈值判断异常状态
3. 检索相关异常规则
4. 构造 Prompt
5. 生成异常原因解释和建议措施
6. 通过 FastAPI 提供 /analyze 接口

## 接口示例
POST /analyze

请求：
{
  "temperature": 36,
  "humidity": 90,
  "co2": 1200,
  "water_usage": 0,
  "time_period": "凌晨2点到早上8点"
}

返回：
{
  "is_abnormal": true,
  "risk_level": "高",
  "reason": "...",
  "suggestion": "...",
  "matched_rules": [...]
}

## 运行方式
pip install -r requirements.txt
python -m uvicorn app:app --reload