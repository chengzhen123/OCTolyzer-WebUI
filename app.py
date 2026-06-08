import streamlit as st
import os
import shutil
import pandas as pd
from PIL import Image
import subprocess

# ==========================================
# ⚙️ 核心配置：离线模型文件路径与数据目录（硬编码）
# ==========================================
# 1. 离线模型路径（请在服务器上修改为真实的本地绝对路径）
CHOROIDALYZER_MODEL_PATH = "/data/cz/OCTolyzer/models/choroidalyzer_weights.pth"
DEEPGPET_MODEL_PATH = "/data/cz/OCTolyzer/models/deepgpet_weights.pth"
SLOSEGMENTER_MODEL_PATH = "/data/cz/OCTolyzer/models/slosegmenter_weights.pth"
AVOSEGMENTER_MODEL_PATH  = "/data/cz/OCTolyzer/models/avosegmenter_weights.pth"
FOVSEGMENTER_MODEL_PATH  = "/data/cz/OCTolyzer/models/fovsegmenter_weights.pth"


# 2. 数据目录（已直接对齐你的 config.txt 物理路径！）
TEMP_INPUT_DIR = "/data/cz/OCTolyzer/demo/input"
TEMP_OUTPUT_DIR = "/data/cz/OCTolyzer/demo/output"

# ==========================================
# 1. 页面基本配置与样式极致优化（解决顶部空行问题）
# ==========================================
st.set_page_config(
    page_title="OCTolyzer 智能分析平台",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 🔥 核心魔改 1：通过 CSS 彻底榨干顶部空白、隐藏无用右上角菜单，让标题上移紧贴地址栏
st.markdown("""
    <style>
        /* 移除 Streamlit 顶部的彩色装饰条 */
        header {visibility: hidden;}
        /* 移除默认主容器的巨大顶部内边距 */
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 0rem !important;
            margin-top: 0rem !important;
        }
        /* 压缩主要元素的纵向边距 */
        h1 {
            margin-top: -1.5rem !important;
            padding-top: 0rem !important;
        }
        div.stButton > button {
            margin-top: 5px !important;
        }
    </style>
""", unsafe_allow_html=True)

st.title("👁️ OCTolyzer 眼科影像全自动量化分析平台")
st.markdown("当前系统运行于完全离线模式。系统将读取根目录下配置好的 `config.txt` 规则执行计算。")
st.write("---")

# 初始化创建必要的虚拟环境目录
VIRTUAL_TORCH_HOME = os.path.join(os.getcwd(), "virtual_torch_home")
VIRTUAL_CHECKPOINTS_DIR = os.path.join(VIRTUAL_TORCH_HOME, "hub", "checkpoints")
os.makedirs(TEMP_INPUT_DIR, exist_ok=True)
os.makedirs(TEMP_OUTPUT_DIR, exist_ok=True)
os.makedirs(VIRTUAL_CHECKPOINTS_DIR, exist_ok=True)

# ==========================================
# 2. 数据导入模块
# ==========================================
st.header("1. 📥 导入眼科影像数据")
uploaded_files = st.file_uploader(
    "从本地电脑拖拽或选择：支持海德堡 `.vol` 原始文件，或普通的 OCT B-scan / SLO 图片",
    type=["vol", "png", "jpg", "jpeg", "tiff"],
    accept_multiple_files=True
)

if uploaded_files:
    if os.path.exists(TEMP_INPUT_DIR):
        shutil.rmtree(TEMP_INPUT_DIR)
    os.makedirs(TEMP_INPUT_DIR, exist_ok=True)

    for uploaded_file in uploaded_files:
        file_path = os.path.join(TEMP_INPUT_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    st.success(f"📂 成功在服务器暂存区载入 {len(uploaded_files)} 个待分析影像文件。")

st.write("---")

# ==========================================
# 3. 执行一键后台离线推理
# ==========================================
st.header("2. ⚙️ 执行自动化量化分析")

models_exist = (
        os.path.exists(CHOROIDALYZER_MODEL_PATH) and
        os.path.exists(DEEPGPET_MODEL_PATH) and
        os.path.exists(SLOSEGMENTER_MODEL_PATH) and
        os.path.exists(AVOSEGMENTER_MODEL_PATH) and
        os.path.exists(FOVSEGMENTER_MODEL_PATH)
)
config_exists = os.path.exists("config.txt")
is_ready_to_run = uploaded_files and models_exist and config_exists

if not models_exist:
    st.error("❌ 后端配置错误：五个模型权重文件中，似乎有文件在本地路径下未找到！请核对路径和文件名。")
if not config_exists:
    st.error("❌ 未在项目根目录下找到 `config.txt` 配置文件，请将您修改好的配置文件放置在根目录下。")

if st.button("🚀 开始一键分析 (Run Inference)", type="primary", disabled=not is_ready_to_run):
    if os.path.exists(TEMP_OUTPUT_DIR):
        try:
            shutil.rmtree(TEMP_OUTPUT_DIR)
        except Exception as e:
            pass
    os.makedirs(TEMP_OUTPUT_DIR, exist_ok=True)

    st.info("⚡ 正在装载本地硬件加速引擎，读取 `config.txt` 策略并重定向实时日志...")
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("正在为您自动链接硬编码模型至隔离推理沙盒...")
        progress_bar.progress(20)

        # 投喂 5 个权重
        shutil.copy(CHOROIDALYZER_MODEL_PATH, os.path.join(VIRTUAL_CHECKPOINTS_DIR, "choroidalyzer_v1.pth"))
        shutil.copy(DEEPGPET_MODEL_PATH, os.path.join(VIRTUAL_CHECKPOINTS_DIR, "deepgpet_weights.pth"))
        shutil.copy(SLOSEGMENTER_MODEL_PATH, os.path.join(VIRTUAL_CHECKPOINTS_DIR, "slosegmenter_weights.pth"))
        shutil.copy(AVOSEGMENTER_MODEL_PATH, os.path.join(VIRTUAL_CHECKPOINTS_DIR, "avosegmenter_weights.pth"))
        shutil.copy(FOVSEGMENTER_MODEL_PATH, os.path.join(VIRTUAL_CHECKPOINTS_DIR, "fovsegmenter_weights.pth"))

        status_text.text("所有硬件及模型资产状态就绪，开始离线运行主 Pipeline (请在终端控制台查看实时日志)...")
        progress_bar.progress(50)

        env = os.environ.copy()
        env["TORCH_HOME"] = VIRTUAL_TORCH_HOME
        env["PYTHONUNBUFFERED"] = "1"

        process = subprocess.Popen(
            ["python", "octolyzer/main.py"],
            stdout=None,
            stderr=None,
            env=env
        )

        exit_code = process.wait()

        if exit_code == 0:
            progress_bar.progress(100)
            status_text.text("推理成功完成！")
            st.success("🎉 分析圆满完成！已提取精确的视网膜/脉络膜空间解谱特征。")
            st.rerun()
        else:
            st.error(f"❌ 离线推理失败，后台退出码 (Exit Code): {exit_code}。请查看服务器终端的详细报错。")

    except Exception as ex:
        st.error(f"❌ 系统运行异常: {str(ex)}")

st.write("---")

# ==========================================
# 4. 结果展示模块 (一屏自适应无滚动条布局)
# ==========================================
st.header("3. 📊 推理结果可视化与数据报表")

if os.path.exists(TEMP_OUTPUT_DIR) and len(os.listdir(TEMP_OUTPUT_DIR)) > 0:

    tab_table, tab_image = st.tabs(["📋 临床量化指标报表 (Excel)", "🖼️ 图像分割与定位视觉结果"])

    # --------------------------------------------------------
    # 标签页 1：Excel 报表
    # --------------------------------------------------------
    with tab_table:
        xlsx_files = []
        for root, dirs, files in os.walk(TEMP_OUTPUT_DIR):
            for file in files:
                if file.endswith('.xlsx') and not file.startswith('~$'):
                    xlsx_files.append(os.path.join(root, file))

        if xlsx_files:
            selected_xlsx = st.selectbox(
                "请选择要查看的数据报表：",
                xlsx_files,
                format_func=lambda x: os.path.relpath(x, TEMP_OUTPUT_DIR),
                key="table_selector"
            )

            df = pd.read_excel(selected_xlsx)
            st.dataframe(df, use_container_width=True)

            with open(selected_xlsx, "rb") as file:
                st.download_button(
                    label="📥 下载当前 Excel 报表",
                    data=file,
                    file_name=os.path.basename(selected_xlsx),
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_table_btn"
                )
        else:
            st.warning("未在输出目录中检索到生成的 Excel (.xlsx) 统计报表。")

    # --------------------------------------------------------
    # 标签页 2：一屏自适应图像（解决需要往下拉的问题）
    # --------------------------------------------------------
    with tab_image:
        img_files = []
        for root, dirs, files in os.walk(TEMP_OUTPUT_DIR):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')) and not file.startswith('.'):
                    img_files.append(os.path.join(root, file))

        if img_files:
            # 采用左右轻分列：左侧放切换器和大小调节，右侧放核心图片，完美利用一屏宽度
            ctrl_col, view_col = st.columns([1, 3])

            with ctrl_col:
                selected_img_path = st.selectbox(
                    "请选择视觉结果图：",
                    img_files,
                    format_func=lambda x: os.path.relpath(x, TEMP_OUTPUT_DIR),
                    key="image_selector"
                )

                # 🔥 核心魔改 2：允许医生在一屏内自由缩放图片宽度，避免大图撑开网页导致必须往下拉
                img_width = st.slider(
                    "📐 调节图像显示大小 (缩放宽度)",
                    min_value=300,
                    max_value=1200,
                    value=650,  # 默认 650 像素，在任何常规屏幕上都属于完美的“一屏完整显示”高度
                    step=50
                )

            with view_col:
                img = Image.open(selected_img_path)
                # 使用固定的宽度（而不是强行填满100%全宽），把图片死死控在“一屏之内”
                st.image(img, caption=f"当前展示: {os.path.basename(selected_img_path)}", width=img_width)
        else:
            st.warning("未在输出目录中检索到可用于呈现的可视化图像结果。")

else:
    st.info("💡 暂无推理结果。请在上方导入数据并点击“开始一键分析”。")