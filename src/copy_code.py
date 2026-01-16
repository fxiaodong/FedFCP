from docx import Document
import os


def copy_code_to_word(folder_path, output_word_path):
    doc = Document()
    # 用于记录是否是第一个文件（可选：避免第一个文件前出现分隔符）
    is_first_file = True

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.py'):  # 仅处理Python文件
                file_path = os.path.join(root, file)

                # 非第一个文件时，先添加文件间隔分隔符
                if not is_first_file:
                    doc.add_paragraph('========== 文件间隔 ==========')
                    # 可选：分隔符后添加空行，提升可读性
                    doc.add_paragraph('')
                else:
                    is_first_file = False

                # 读取文件内容（增加异常处理，避免编码/文件读取错误）
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        code = f.read()
                except UnicodeDecodeError:
                    # 兼容其他编码格式（如gbk）
                    with open(file_path, 'r', encoding='gbk') as f:
                        code = f.read()
                except Exception as e:
                    code = f"文件读取失败：{str(e)}"

                # 添加文件名作为标题（包含完整路径，便于定位）
                doc.add_heading(f"文件：{file_path}", level=1)
                # 添加代码内容（使用等宽字体，更贴近代码样式）
                code_para = doc.add_paragraph()
                code_run = code_para.add_run(code)
                code_run.font.name = 'Consolas'  # 代码专用等宽字体
                code_run.font.size = doc.styles['Normal'].font.size  # 保持默认字号
                # 添加分页符（每个文件独立一页）
                doc.add_page_break()

    # 保存文档
    doc.save(output_word_path)
    print(f"文档已生成：{output_word_path}")


# 使用示例
if __name__ == '__main__':
    folder_path = '../src'  # 你的项目文件夹路径
    output_word_path = 'FedFCP代码.docx'  # 输出txt档的路径和文件名
    copy_code_to_word(folder_path, output_word_path)