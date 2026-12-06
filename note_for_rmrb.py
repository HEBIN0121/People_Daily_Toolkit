# -*- coding: utf-8 -*-
"""
人民日报PDF智能分析工具 - 高级写作素材提取专版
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
    使用大语言模型提取高级写作素材
    """
    # 初始化OpenAI客户端（智谱接口）
    client = OpenAI(
        api_key=os.environ.get("ZHIPU_API_KEY"),
        base_url="https://open.bigmodel.cn/api/paas/v4/",
    )

    # 防御性截断：人民日报前半部分多为会议新闻，后半部分是副刊、理论版（金句高发区）
    # 若全文过长，只截取后 40000 字，防止免费大模型因为上下文超载而报错死机
    if len(content) > 40000:
        analyze_content = content[-40000:]
    else:
        analyze_content = content

    chat_completion = client.chat.completions.create(
        model="glm-4-flash",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一位顶级的中国文学编辑和公文写作教练。你收到了一份《人民日报》的纯文本。\n"
                    "请彻底忽略前文枯燥的会议新闻和领导讲话，像淘金一样，在文中寻找**最高质量的写作素材**。\n\n"
                    "请严格按照以下三个维度进行摘录，并且给出专业的简评（以便我学习）：\n\n"
                    "### 💡 哲理金句（人生感悟、申论论点）\n"
                    "- **原句**：摘录富含深刻哲理、能作为写作论点的原话。\n"
                    "- **简评**：一句话说明这句话为什么好，适合用在什么主题（如：奋斗、青春、坚守等）。\n\n"
                    "### ✨ 神仙排比（气势磅礴、句式工整）\n"
                    "- **原句**：摘录句式整齐、气势宏大、极具节奏感的排比句。\n"
                    "- **简评**：一句话点出它的结构美感。\n\n"
                    "### ✍️ 绝美文学修辞（画面感、抒情、古诗词）\n"
                    "- **原句**：摘录文笔极佳、有画面感、比喻拟人生动，或引用的高级古诗词。\n"
                    "- **简评**：一句话赏析其遣词造句的妙处。\n\n"
                    "**严格要求**：\n"
                    "1. 必须摘录原话！**绝对不准编造、不准缩写原句**。\n"
                    "2. 严禁出现“重大事件”、“会议指出”等新闻词汇。\n"
                    "3. 如果某一类确实没有，写“今日暂无”即可。"
                ),
            },
            {"role": "user", "content": analyze_content},
        ],
        stream=True,
        max_tokens=3000,              
        temperature=0.4,              # 调低一点温度，让提取更忠于原文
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
        print("\n开始AI提取高级写作素材...")
        markdown_note = extract_info(content)
        print("\nAI分析完成")
        
        # 重新获取日期字符串（确保文件名日期准确）
        current_date = datetime.now().strftime("%Y-%m-%d")
        # 生成文艺的文件名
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
