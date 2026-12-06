# -*- coding: utf-8 -*-
"""
每日爆款励志金句生成器 (人民日报夜读风格)
"""

from datetime import datetime
import os
import requests
from openai import OpenAI

date_str = datetime.now().strftime('%Y-%m-%d')

def get_daily_quotes():
    """
    从免费 API 获取顶级文学/哲学/诗词句子作为素材
    """
    # c=d(文学) c=i(诗词) c=k(哲学)
    url = "https://v1.hitokoto.cn/?c=d&c=i&c=k&encode=json&charset=utf-8"
    quotes = []
    try:
        # 抓取 5 条灵感素材
        for _ in range(5):
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                quotes.append(f"{data['hitokoto']} —— {data['from']}")
    except Exception as e:
        print(f"获取素材失败: {e}")
        return "千山万水，不负韶华。"
    
    return "\n".join(quotes)

def extract_info(material):
    """
    使用 AI 将素材“洗”成人民日报夜读风格
    """
    client = OpenAI(
        api_key=os.environ.get("ZHIPU_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )

    chat_completion = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一位拥有千万粉丝的公众号主编，专门负责撰写《人民日报·夜读》栏目。\n"
                    "你写的文章温暖、有力量、金句频出，经常被用作朋友圈文案和申论素材。\n"
                    "下面我会给你几条文学/诗词素材作为灵感。请你在此基础上，**彻底抛开原本枯燥的解释，创作出 3 段高质量的励志语录**。\n"
                    "要求：\n"
                    "1. 不要用公文词汇，要用谈心、治愈的语气。\n"
                    "2. 排版要适合手机阅读，加上极具感染力的标题。\n"
                    "3. 就像这段话一样有力量：'努力是很难，但永远要记住，如果不努力，就会一直很难。造船的目的从来不是停在港湾，而是冲击风浪。'\n\n"
                    "请按以下格式输出（字数300-500字）：\n"
                    "### 🌟 关于努力：只有足够努力，才会足够幸运\n"
                    "（内容...）\n\n"
                    "### 🛡️ 关于靠自己：你要做自己的靠山\n"
                    "（内容...）\n\n"
                    "### ☀️ 关于心态：向阳而生，何惧悲伤\n"
                    "（内容...）"
                ),
            },
            {"role": "user", "content": f"这是今天的灵感素材：\n{material}"},
        ],
        stream=True,
        temperature=0.8, # 调高温度，让 AI 发挥想象力去“洗稿”
        max_tokens=1000,              
    )

    mycontent = ""
    for chunk in chat_completion:
        if not chunk.choices or len(chunk.choices) == 0:
            continue
        choice = chunk.choices[0]
        if hasattr(choice.delta, "content") and choice.delta.content:
            print(choice.delta.content, end="", flush=True)
            mycontent = mycontent + choice.delta.content
            
    return mycontent

def main():
    try:
        print("正在获取今日灵感素材...")
        material = get_daily_quotes()
        print(f"获取成功：\n{material}\n")
        
        print("开始创作夜读风格金句...")
        markdown_note = extract_info(material)
        print("\n创作完成！")
        
        current_date = datetime.now().strftime("%Y-%m-%d")
        output_filename = f"每日金句_{current_date}.md"
        
        with open(output_filename, "w", encoding="utf-8") as file:
            print(markdown_note, file=file)
            
        print(f"分析结果已保存到: {output_filename}")
        
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")

if __name__ == "__main__":
    main()
