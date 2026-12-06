# -*- coding: utf-8 -*-
"""
人民日报PDF智能分析工具 - 人生与文学摘抄专版
"""

from datetime import datetime
import os
from openai import OpenAI
from PyPDF2 import PdfReader

# 获取当前日期字符串，用于文件名命名
date_str = datetime.now().strftime('%Y-%m-%d')


def read_pdf(pdf_path):
    """
    从PDF文件中提取文本内容
    """
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_info(content):
    """
    使用大语言模型提取励志语录和文学句子
    """
    # 初始化OpenAI客户端（智谱接口）
    client = OpenAI(
        api_key=os.environ.get("ZHIPU_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )

    # 核心：直接全文喂给 AI，并在 System 中强指令过滤新闻
    chat_completion = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一位资深的文学编辑和语文老师。你收到了一份《人民日报》的文本。\n"
                    "这份报纸里有很多枯燥的新闻会议，**请务必忽略它们**！\n"
                    "你需要像淘金一样，只去文中寻找以下两类内容：\n\n"
                    "1. **人生励志语录**：能够振奋人心、给人力量、蕴含人生哲理的句子。\n"
                    "2. **高质量文学句子**：文笔优美、有画面感、有诗意的句子，或者引用的古诗词。\n\n"
                    "**要求**：\n"
                    "- 直接摘录原话，不要做长篇大论的解释。\n"
                    "- 绝对不要出现“重大事件”、“评论员文章”等新闻词汇。\n"
                    "- 如果遇到重复的内容，只保留一句。\n"
                    "- 按以下 Markdown 格式输出：\n\n"
                    "### 💡 人生励志语录\n"
                    "- 句子1\n"
                    "- 句子2\n\n"
                    "### ✍️ 高质量文学句子\n"
                    "- 句子1\n"
                    "- 句子2\n\n"
                    "如果确实没有，就写“今日暂无”。"
                ),
            },
            {"role": "user", "content": content},
        ],
        stream=True,
        max_tokens=2500,              
        temperature=0.5,              # 稍微调高，让提取的句子更有美感
        top_p=0.8,                    
        frequency_penalty=1.0,        # 强力防复读
        presence_penalty=0.5          
    )

    # 处理流式输出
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
    """
    主函数 - 程序执行入口
    """
    try:
        # 直接读取合并后的单一 PDF 文件 
        rmrb_pdf_file = f"storage/downloads/rmrb/rmrb_{date_str}.pdf"
        
        if not os.path.exists(rmrb_pdf_file):
            print(f"错误: 找不到合并后的PDF文件 '{rmrb_pdf_file}'")
            return

        print(f"正在读取合并后的PDF文件: {rmrb_pdf_file}")
        # 提取PDF文本内容
        content = read_pdf(rmrb_pdf_file)
        print(f"PDF文本提取完成，内容总长度: {len(content)} 字符")
        
        # 使用AI进行智能分析
        print("\n开始AI提取人生励志与文学句子...")
        markdown_note = extract_info(content)
        print("\nAI分析完成")
        
        # 重新获取日期字符串（确保文件名日期准确）
        current_date = datetime.now().strftime("%Y-%m-%d")
        # 改一个文艺一点的文件名
        output_filename = f"人民日报_金句摘抄_{current_date}.md"
        
        # 保存分析结果到Markdown文件
        with open(output_filename, "w", encoding="utf-8") as file:
            print(markdown_note, file=file)
            
        print(f"\n分析结果已保存到: {output_filename}")
        
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        print("请检查网络连接和API配置")


if __name__ == "__main__":
    main()
