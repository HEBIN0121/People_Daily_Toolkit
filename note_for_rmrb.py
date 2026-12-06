# -*- coding: utf-8 -*-
"""
人民日报PDF智能分析工具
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

    # 创建聊天完成请求
    chat_completion = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "该内容是报纸pdf识别的，内容连续性可能有问题，请你理顺后，"
                    "然后详尽完成下列任务，要详细，尽可能多："
                    "1.报纸中出现的重大事件；"
                    "2.评论员文章；"
                    "3.金句、典故、古语；"
                    "4.优秀词组、新词。"
                ),
            },
            {"role": "user", "content": content},
        ],
        stream=True,
        max_tokens=4000,              
        temperature=0.2,              
        top_p=0.8,                    
        frequency_penalty=0,          
        presence_penalty=0            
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
    主函数 - 程序执行入口 (最终修正版)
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
        print(f"PDF文本提取完成，内容长度: {len(content)} 字符")
        
        # 使用AI进行智能分析
        print("\n开始AI分析...")
        markdown_note = extract_info(content)
        print("\nAI分析完成")
        
        # 重新获取日期字符串（确保文件名日期准确）
        current_date = datetime.now().strftime("%Y-%m-%d")
        output_filename = f"人民日报_{current_date}.md"
        
        # 保存分析结果到Markdown文件
        with open(output_filename, "w", encoding="utf-8") as file:
            print(markdown_note, file=file)
            
        print(f"\n分析结果已保存到: {output_filename}")
        
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        print("请检查网络连接和API配置")


if __name__ == "__main__":
    main()
