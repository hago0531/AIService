import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

# 모델 로드
model_name = "skt/kogpt2-base-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def summarize_kogpt2(text):
    # 간단한 프롬프트 구성
    prompt = f"다음 글을 1~2문장으로 간단히 요약해주세요.\n{text}\n요약:"
    inputs = tokenizer(prompt, return_tensors="pt")
    
    output = model.generate(
    **inputs,
    max_length=50,       # 생성 길이 제한
    num_beams=5,
    no_repeat_ngram_size=2,
    early_stopping=True
)
    
    summary = tokenizer.decode(output[0], skip_special_tokens=True)
    # "요약:" 뒤 문장만 추출
    if "요약:" in summary:
        summary = summary.split("요약:")[-1].strip()
    return summary

# Gradio UI
iface = gr.Interface(
    fn=summarize_kogpt2,
    inputs=gr.Textbox(lines=5, placeholder="요약할 문장을 입력하세요"),
    outputs="text",
    title="KoGPT2 요약 AI",
    description="무료 KoGPT2 모델을 이용해 한국어 문장을 간단히 요약합니다."
)

iface.launch()
