# -*- coding: utf-8 -*-
"""
人民日报PDF智能分析工具 - 文学金句提取专版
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
    使用大语言模型对文本内容进行智能分析 (智谱 GLM-4-Flash)
    """
    # 初始化OpenAI客户端（使用智谱接口）
    client = OpenAI(
        api_key=os.environ.get("ZHIPU_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )

    # 核心技巧：跳过前面的新闻，直接截取最后 30000 字（副刊、文化版通常在后半部分）
    if len(content) > 30000:
        analyze_content = content[-30000:]
    else:
        analyze_content = content

    # 创建聊天完成请求 (已优化提示词，专注提取金句)
    chat_completion = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个资深的文学编辑。以下内容是从《人民日报》后半部分提取的文本（包含副刊、文化、评论版面）。\n"
                    "请你在这些文本中，专门寻找并提取极具文学性和学习价值的内容，要求**精炼、准确、绝对不要废话和重复**。请按以下格式输出：\n\n"
                    "### 🌟 今日金句\n"
                    "- 摘录富有哲理、文采斐然的原话。\n"
                    "- 注明大概出处（如某篇文章的标题）。\n\n"
                    "### 📚 典故与古语\n"
                    "- 提炼文中引用的古诗词、历史典故，并做简短解释。\n\n"
                    "### ✨ 高级词汇\n"
                    "- 列出文中极具表现力的好词、新词。\n\n"
                    "注意：如果实在没有金句或典故，就如实写“今日版面暂无”，绝不要编造。"
                ),
            },
            {"role": "user", "content": analyze_content},
        ],
        stream=True,
        max_tokens=2500,              # 输出字数限制
        temperature=0.4,              # 稍微提高一点温度，让提取的词汇更有文采
        top_p=0.8,                    
        frequency_penalty=1.0,        # 强制防复读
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
        print("\n开始AI提取文学金句...")
        markdown_note = extract_info(content)
        print("\nAI分析完成")
        
        # 重新获取日期字符串（确保文件名日期准确）
        current_date = datetime.now().strftime("%Y-%m-%d")
        output_filename = f"人民日报_金句_{current_date}.md" # 顺便修改了文件名，方便辨识
        
        # 保存分析结果到Markdown文件
        with open(output_filename, "w", encoding="utf-8") as file:
            print(markdown_note, file=file)
            
        print(f"\n分析结果已保存到: {output_filename}")
        
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        print("请检查网络连接和API配置")


if __name__ == "__main__":
    main()
