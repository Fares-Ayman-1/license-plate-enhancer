import os

HERE = os.path.abspath(SPECPATH)
SKIP_MODULES = ["torch", "torchvision", "easyocr", "tensorflow", "IPython", "jupyter", "notebook", "PyQt5", "PyQt6",
                "PySide2", "PySide6", "docx", "pptx", "fitz", "sklearn", "pyarrow", "cryptography", "lxml", "cramjam",
                "fastparquet", "sqlalchemy", "openpyxl", "xlsxwriter", "numba", "h5py", "tables", "bs4", "pytest"]
SKIP_FILES = ("opencv_videoio_ffmpeg",)

a = Analysis(
    [os.path.join(HERE, "gui.py")],
    pathex=[HERE],
    datas=[(os.path.join(HERE, "assets"), "assets"), (os.path.join(HERE, "fonts"), "fonts"),
           (os.path.join(HERE, "results", "parameters.csv"), "results")],
    excludes=SKIP_MODULES,
)
a.binaries = [b for b in a.binaries if not os.path.basename(b[0]).startswith(SKIP_FILES)]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="LicensePlateEnhancer",
    console=False,
    upx=False,
    icon=os.path.join(HERE, "assets", "app.ico"),
)
