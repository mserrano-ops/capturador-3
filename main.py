import traceback
import sys
import pytesseract
import pyautogui
import os
import numpy as np
import math
import logging
import json
import io
import datetime
import cv2
import concurrent.futures
import collections
import re

from PyQt5.QtWidgets import (
    QApplication, QSystemTrayIcon, QMenu, QMessageBox, QWidget, QVBoxLayout, QLabel, QTextEdit, QPushButton, QDialog, QProgressBar,QHBoxLayout
)
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import Qt
from PIL import Image

logging.basicConfig(level=logging.ERROR)

# PSM CONFIG

# 0. Orientation and script detection (OSD) only.
# 1. Automatic page segmentation with OSD.
# 2.Automatic page segmentation, but no OSD, or OCR. (not implemented)
# 3.Fully automatic page segmentation, but no OSD. (Default)
# 4.Assume a single column of text of variable sizes.
# 5.Assume a single uniform block of vertically aligned text.
# 6.Assume a single uniform block of text.
# 7.Treat the image as a single text line.
# 8.Treat the image as a single word.
# 9.Treat the image as a single word in a circle.
# 10.Treat the image as a single character.
# 11.Sparse text. Find as much text as possible in no particular order.
# 12.Sparse text with OSD.
# 13.Raw line. Treat the image as a single text line, bypassing hacks that are Tesseract-specific.

# PSMLIST = [1, 3, 4, 6, 11, 12]G

# OCR configuration
PSMLIST = [3, 6, 11]
TEST = "1"
TESTMODE = False
VERBOSE = False
AUTOCLEAN = False
DEVMODE = False

# Visit type mapping
VISIT_TYPE_MAP = {
    "ADULT": "Adult Patient Visit",
    "BEHAV F/U": "(ABOVE 8 YEARS)",
    "BEHAV NEW": "(NEW Behovior Visit (new or old pt))",
    "BH F/U": "(UNDER 8 YRS)",
    "F/U": "Follow Up Visit",
    "NB": "Newborn Initial",
    "NP-SV": "New Patient - Sick Visit",
    "NP-WC": "New Patient - Well Visit",
    "NV": "Nurse Visit",
    "SP": "Sports Physical",
    "SV": "Sick Visit",
    "TELHEALTH": "TELHEALTH",
    "WC": "Well Child",
    "WLK": "Walk-in (no appt)"
}

def get_base_path():
    # Returns the base path for resources
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))

BASE_PATH = get_base_path()

def resource(*path_parts):
    # Returns the absolute path for a resource
    return os.path.join(BASE_PATH, *path_parts)

TESSERACT_PATH = resource("Tesseract-OCR", "tesseract.exe")
CAPTURE_PATH = resource("test-samples", "screen_capture.png")
TEXT_JSON_PATH = resource("test-samples", "text.json")
TEST_JPEG = lambda test: resource(f"test-{test}.jpeg")

def loadprevdata():
    # Loads previous OCR data from JSON file
    try:
        if getattr(sys, 'frozen', False):
            base_path = sys._MEIPASS
        else:
            base_path = os.path.dirname(__file__)
        json_path = os.path.join(base_path, "test-samples", "text.json")
        with open(json_path, "r", encoding="utf-8") as f:
            datainmemory = json.load(f)
    except Exception:
        datainmemory = {"data": []}
    return datainmemory

def capture_screen():
    # Captures the screen or loads a test image, applies preprocessing, and saves the result
    if TESTMODE:
        with open(TEST_JPEG(TEST), "rb") as f:
            image_bytes = f.read()
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
    else:
        screenshot = pyautogui.screenshot()
        buffer = io.BytesIO()
        screenshot.save(buffer, format="PNG")
        buffer.seek(0)
        img = cv2.imdecode(np.frombuffer(buffer.read(), np.uint8), cv2.IMREAD_COLOR)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a, b))
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    _, th3 = cv2.threshold(gray, 200, 255, cv2.THRESH_TRUNC)
    _, final_img = cv2.threshold(th3, 50, 255, cv2.THRESH_TOZERO)
    cv2.imwrite(CAPTURE_PATH, final_img)
    return final_img

def ocr_worker(psm: int, img: np.ndarray) -> dict:
    # Runs OCR for a given PSM mode
    pil_img = Image.fromarray(img)
    return pytesseract.image_to_data(
        pil_img,
        config=f"--psm {psm}",
        lang="eng",
        output_type=pytesseract.Output.DICT,
    )

def show_loading(parent=None, message="Processing..."):
    # Shows a modal loading dialog
    loading = QDialog(parent)
    loading.setWindowTitle("Please wait")
    loading.setModal(True)
    layout = QVBoxLayout()
    label = QLabel(message)
    layout.addWidget(label)
    progress = QProgressBar()
    progress.setRange(0, 0)
    layout.addWidget(progress)
    loading.setLayout(layout)
    loading.resize(250, 100)
    loading.show()
    QApplication.processEvents()
    return loading

def afinar_resultados(datos):
    print("Refining results...", datos)
    # Refines the visit-type field using VISIT_TYPE_MAP
    visit_type_raw = datos.get("visit-type", "").upper()
    for key, value in VISIT_TYPE_MAP.items():
        if key in visit_type_raw or value.lower() in visit_type_raw.lower():
            datos["visit-type"] = value
            break
    return datos

def process_image(img: np.ndarray = None):
    # Processes the image with OCR using multiple PSM modes
    if img is None:
        img = cv2.imread(CAPTURE_PATH)
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
    output = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(ocr_worker, psm, img): psm for psm in PSMLIST}
        for future in concurrent.futures.as_completed(futures):
            psm = futures[future]
            try:
                raw = future.result()
                outtext = "level  page_num  block_num  par_num  line_num  word_num  left  top  width  height  conf  text \n"
                datalist = []
                for i in range(len(raw["conf"])):
                    entry = {key: raw[key][i] for key in raw}
                    outtext += "   ".join(str(v) for v in entry.values()) + "\n"
                    datalist.append(entry)
                output.append({"raw": raw, "string": outtext, "datalist": datalist})
            except Exception as e:
                print(f"OCR failed for PSM {psm}: {e}")
                print(json.dumps(output, indent=4))
    if AUTOCLEAN and os.path.exists(CAPTURE_PATH):
        os.remove(CAPTURE_PATH)
   

    return output

def findareas(boolvalue, data: list = []):
    # Finds areas of interest in the OCR data
    if not boolvalue:
        data = loadprevdata()["data"]
    area_1 = [
        ("calendar", "patients"),
        ("patient", "actions:"),
        ("financials", "reports"),
        ("athenaone", "calendar"),
    ]
    area_2 = [
        ("appointment", "information"),
        ("scheduling", "provider"),
        ("contact", "appointments"),
        ("appt", "type"),
    ]
    area_3 = [
        ("appointment", "on"),
        ("info", "hub"),
        ("acc", "no."),
        ("open", "cases"),
    ]
    area_4 = [
        ("appointment", "on"),
        ("visit", "type"),
        ("visit", "only"),
        ("open", "cases"),
    ]
    area_5 = [
        ("visit", "type"),
        ("visit", "status"),
        ("acc", "no."),
        ("open", "cases"),
    ]
    checkduolist = [area_1, area_2, area_3, area_4, area_5]
    areapoints = [
        {"top": 0, "bottom": 0, "right": 0, "left": 0},
        {"top": 0, "bottom": 0, "right": 0, "left": 0},
        {"top": 0, "bottom": 0, "right": 0, "left": 0},
        {"top": 0, "bottom": 0, "right": 0, "left": 0},
        {"top": 0, "bottom": 0, "right": 0, "left": 0},
    ]
    for psm in range(len(data)):
        checkdata = [x for x in data[psm]["datalist"] if x["conf"] >= 0]
        for index in range(len(checkdata)):
            if (
                str(checkdata[index]["text"]).lower()
                in [
                    "acc",
                    "no.",
                    "only",
                    "status",
                    "open",
                    "cases",
                    "web",
                    "enable",
                    "info",
                    "hub",
                    "scheduling",
                    "provider",
                    "appointments",
                    "appointment",
                    "visit",
                    "type*",
                    "athenaone",
                    "calendar",
                    "patient",
                    "patients",
                    "claims",
                    "financials",
                    "reports",
                    "appt",
                    "type",
                    "contact",
                    "actions:",
                ]
                and len(checkdata) > index + 1
            ):
                # Area detection logic
                if str(checkdata[index]["text"]).lower() == "visit":
                    if len(checkdata[index]["text"]) >= 4:
                        if str(checkdata[index + 1]["text"][:4]).lower() == "type":
                            checkduo = (
                                str(checkdata[index]["text"]).lower(),
                                str(checkdata[index + 1]["text"][:4]).lower(),
                            )
                        else:
                            checkduo = (
                                str(checkdata[index]["text"]).lower(),
                                str(checkdata[index + 1]["text"]).lower(),
                            )
                    else:
                        checkduo = (
                            str(checkdata[index]["text"]).lower(),
                            str(checkdata[index + 1]["text"]).lower(),
                        )
                else:
                    checkduo = (
                        str(checkdata[index]["text"]).lower(),
                        str(checkdata[index + 1]["text"]).lower(),
                    )
                if checkduo in checkduolist[0]:
                    caseint = checkduolist[0].index(checkduo)
                    match caseint:
                        case 0:
                            areapoints[0]["top"] = (
                                checkdata[index]["top"] + checkdata[index]["height"]
                            )
                        case 1:
                            areapoints[0]["bottom"] = checkdata[index]["top"]
                        case 2:
                            areapoints[0]["right"] = checkdata[index]["left"]
                        case 3:
                            areapoints[0]["left"] = checkdata[index]["left"]
                if checkduo in checkduolist[1]:
                    caseint = checkduolist[1].index(checkduo)
                    match caseint:
                        case 0:
                            areapoints[1]["top"] = (
                                checkdata[index]["top"] + checkdata[index]["height"]
                            )
                        case 1:
                            areapoints[1]["bottom"] = checkdata[index]["top"]
                        case 2:
                            areapoints[1]["right"] = checkdata[index]["left"]
                        case 3:
                            areapoints[1]["left"] = checkdata[index]["left"]
                if checkduo in checkduolist[2]:
                    caseint = checkduolist[2].index(checkduo)
                    match caseint:
                        case 0:
                            areapoints[2]["top"] = (
                                checkdata[index]["top"] - checkdata[index]["height"]
                            )
                            areapoints[2]["bottom"] = (
                                checkdata[index]["top"] + 1 + checkdata[index]["height"]
                            )
                        case 1:
                            areapoints[2]["bottom"] = checkdata[index]["top"]
                        case 2:
                            areapoints[2]["right"] = checkdata[index]["left"]
                        case 3:
                            areapoints[2]["left"] = checkdata[index]["left"]
                if checkduo in checkduolist[3]:
                    caseint = checkduolist[3].index(checkduo)
                    match caseint:
                        case 0:
                            areapoints[3]["top"] = (
                                checkdata[index]["top"] + checkdata[index]["height"]
                            )
                        case 1:
                            areapoints[3]["bottom"] = checkdata[index]["top"]
                        case 2:
                            areapoints[3]["right"] = checkdata[index]["left"]
                        case 3:
                            areapoints[3]["left"] = (
                                checkdata[index]["left"] - checkdata[index]["width"]
                            )
                if checkduo in checkduolist[4]:
                    caseint = checkduolist[4].index(checkduo)
                    match caseint:
                        case 0:
                            areapoints[4]["top"] = (
                                checkdata[index]["top"] - checkdata[index]["height"]
                            )
                        case 1:
                            areapoints[4]["bottom"] = checkdata[index]["top"]
                        case 2:
                            areapoints[4]["right"] = checkdata[index]["left"]
                        case 3:
                            areapoints[4]["left"] = checkdata[index]["left"]
    outareas = []
    for area in areapoints:
        position = areapoints.index(area)
        checkarea = []
        blacklist = [
            "|",
            "",
            " ",
            "  ",
            "   ",
            "    ",
            "     ",
            "      ",
            "       ",
            "        ",
            "         ",
            "          ",
        ]
        for psm in range(len(data)):
            outlist = [
                x
                for x in data[psm]["datalist"]
                if x["conf"] > 0 and x["text"] not in blacklist
            ]
            outlist = [x for x in outlist if x["top"] >= area["top"]]
            outlist = [x for x in outlist if x["top"] < area["bottom"]]
            outlist = [x for x in outlist if x["left"] < area["right"]]
            outlist = [x for x in outlist if x["left"] >= area["left"]]
            checkarea.append(outlist)
        outareas.append(checkarea)
    if not boolvalue:
        findwords(outareas)
    return outareas

def findwords(data: list):
    # Extracts fields from OCR areas
    ret = []
    for area in range(len(data)):
        if area == 0:
            label_1 = []
            label_2 = []
            label_3 = []
            for psm in range(len(data[area])):
                toplist = []
                set1 = []
                set2 = []
                for index in range(len(data[area][psm])):
                    toplist.append(data[area][psm][index]["top"])
                for index in range(len(data[area][psm])):
                    if data[area][psm][index]["top"] == min(toplist):
                        cap = data[area][psm][index]["top"] + math.ceil(
                            data[area][psm][index]["height"] * 1.1
                        )
                        set1 = [x["text"] for x in data[area][psm] if x["top"] < cap]
                        set2 = [x["text"] for x in data[area][psm] if x["top"] >= cap]
                dobcheck = ""
                date_pattern = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},\s+\d{4}\b", re.IGNORECASE)
                for i in set2:
                    match = date_pattern.search(i)
                    if match:
                        dobcheck = match.group(0)
                if len(set1) > 0:
                    label_1.append(set1[0])
                if len(set1) > 1:
                    label_2.append(set1[1])
                if dobcheck != "":
                    label_3.append(dobcheck)
            if len(label_1) > 0:
                label_0_name = collections.Counter(label_1).most_common(1)[0][0]
                ret.append({"name": label_0_name})
            if len(label_2) > 0:
                label_0_lastname = collections.Counter(label_2).most_common(1)[0][0]
                ret.append({"lastname": label_0_lastname})
            if len(label_3) > 0:
                label_0_dob = collections.Counter(label_3).most_common(1)[0][0]
                ret.append({"dob": label_0_dob})
        if area == 1:
            label_1 = []
            for psm in range(len(data[area])):
                set1 = []
                for index in range(len(data[area][psm])):
                    if str(data[area][psm][index]["text"]).lower() == "type":
                        captop = data[area][psm][index]["top"] + math.ceil(
                            data[area][psm][index]["height"] * 1.1
                        )
                        capleft = data[area][psm][index]["left"] + math.ceil(
                            data[area][psm][index]["width"] * 1.1
                        )
                        set1 = [
                            x["text"]
                            for x in data[area][psm]
                            if x["top"] < captop and x["left"] >= capleft
                        ]
                if len(set1) > 0:
                    label_1.append(set1)
            if len(label_1) > 0:
                label_1_type = " ".join(max(label_1, key=len))
                ret.append({"appt-type": label_1_type})
        if area == 2:
            days = [
                "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
            ]
            months = [
                "january", "february", "march", "april", "may", "june", "july", "august",
                "september", "october", "november", "december", "jan", "feb", "mar", "apr",
                "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
            ]
            numb = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
            label_1 = []
            label_2 = []
            label_3 = []
            for psm in range(len(data[area])):
                set1 = []
                set2 = []
                set3 = []
                for index in range(len(data[area][psm])):
                    if str(data[area][psm][index]["text"]).lower() == "on":
                        if (
                            str(data[area][psm][index + 1]["text"])
                            .lower()
                            .split(",")[0]
                            in days
                            or str(data[area][psm][index + 1]["text"])
                            .lower()
                            .split(".")[0]
                            in days
                        ):
                            if (
                                str(data[area][psm][index + 2]["text"])
                                .lower()
                                .split(",")[0]
                                in months
                            ):
                                if int(
                                    str(data[area][psm][index + 3]["text"])
                                    .lower()
                                    .split(",")[0]
                                    .split(".")[0]
                                    .split(";")[0]
                                ) in range(1, 32):
                                    if (
                                        len(
                                            str(data[area][psm][index + 4]["text"])
                                            .lower()
                                            .split(",")[0]
                                        )
                                        == 4
                                    ):
                                        set1.append(data[area][psm][index + 5]["text"])
                                        set2.append(data[area][psm][index + 6]["text"])
                    if str(data[area][psm][index]["text"][:3]).lower() in months:
                        if str(data[area][psm][index - 2]["text"]).lower() != "on":
                            dobmin = index
                            dobmax = 0
                            for i in range(index, len(data[area][psm])):
                                arr = data[area][psm][i]["text"]
                                templen = len(arr)
                                if templen >= 4:
                                    if (
                                        arr[0] in numb
                                        and arr[1]
                                        and arr[2] in numb
                                        and arr[3] in numb
                                    ):
                                        dobmax = i
                            if dobmax > 0:
                                temset = []
                                for i in range(dobmin, dobmax):
                                    temset.append(data[area][psm][i]["text"])
                                temset.append(data[area][psm][dobmax]["text"][:4])
                                if len(temset) > 0:
                                    set3.append(" ".join(temset))
                if len(set1) > 0:
                    label_1.append(" ".join(set1))
                if len(set2) > 0:
                    label_2.append(" ".join(set2))
                if len(set3) > 0:
                    label_3.append(" ".join(set3))
            if len(label_1) > 0:
                label_2_name = collections.Counter(label_1).most_common(1)[0][0]
                ret.append({"name": label_2_name})
            if len(label_2) > 0:
                label_2_lastname = collections.Counter(label_2).most_common(1)[0][0]
                ret.append({"lastname": label_2_lastname})
            if len(label_3) > 0:
                label_2_dob = collections.Counter(label_3).most_common(1)[0][0]
                ret.append({"dob": label_2_dob})
        if area == 3:
            label_1 = []
            label_2 = []
            for psm in range(len(data[area])):
                botcap = 0
                leftcap = 0
                for index in range(len(data[area][psm])):
                    if len(data[area][psm][index]["text"]) >= 7:
                        if str(data[area][psm][index]["text"]).lower()[:7] == "patient":
                            botcap = data[area][psm][index]["top"] + math.ceil(
                                data[area][psm][index]["height"] * 1.1
                            )
                            leftcap = data[area][psm][index]["left"] + math.ceil(
                                data[area][psm][index]["height"] * 1.1
                            )
                subset = [
                    x["text"]
                    for x in data[area][psm]
                    if x["top"] < botcap and x["left"] >= leftcap
                ]
                if len(subset) > 0:
                    label_1.append(subset[0])
                if len(subset) > 1:
                    label_2.append(subset[1])
            if len(label_1) > 0:
                label_3_name = collections.Counter(label_1).most_common(1)[0][0]
                ret.append({"name": label_3_name})
            if len(label_2) > 0:
                label_3_lastname = collections.Counter(label_2).most_common(1)[0][0]
                ret.append({"lastname": label_3_lastname})
        # if area == 4:
        #     label_1 = []
        #     for psm in range(len(data[area])):
        #         visit = [0, 0]
        #         subset1 = []
        #         for index in range(len(data[area][psm])):
        #             if str(data[area][psm][index]["text"]).lower() == "type*":
        #                 visit[0] = data[area][psm][index]["top"] + math.ceil(
        #                     data[area][psm][index]["height"] * 1.1
        #                 )
        #                 visit[1] = data[area][psm][index]["left"] + math.ceil(
        #                     data[area][psm][index]["width"] * 1.1
        #                 )
        #         if visit[0] != 0 and visit[1] != 0:
        #             subset1 = [
        #                 x["text"]
        #                 for x in data[area][psm]
        #                 if x["top"] < visit[0]
        #                 and x["left"] >= visit[1]
        #             ]
        #         if len(subset1) > 0:
        #             label_1.append(" ".join(subset1))
        #     if len(label_1) > 0:
        #         label_4_type = collections.Counter(label_1).most_common(1)[0][0]
        #         ret.append({"visit-type": label_4_type})
    if area == 4:
        label_1 = []
        print("Area 4 OCR texts:", [x["text"] for x in data[area][psm]])
        for psm in range(len(data[area])):
            visit = [0, 0]
            subset1 = []
            for index in range(len(data[area][psm])):
                if str(data[area][psm][index]["text"]).lower().startswith("type"):
                    visit[0] = data[area][psm][index]["top"] + math.ceil(
                        data[area][psm][index]["height"] * 1.1
                    )
                    visit[1] = data[area][psm][index]["left"] + math.ceil(
                        data[area][psm][index]["width"] * 1.1
                    )
            if visit[0] != 0 and visit[1] != 0:
                subset1 = [
                    x["text"]
                    for x in data[area][psm]
                    if x["top"] < visit[0]
                    and x["left"] >= visit[1]
                ]
            if len(subset1) > 0:
                label_1.append(" ".join(subset1))
        print("visit-type candidates:", label_1)  # <-- Add this line
        if len(label_1) > 0:
            label_4_type = collections.Counter(label_1).most_common(1)[0][0]
            ret.append({"visit-type": label_4_type})
    return ret

class ResultadosDialog(QDialog):
    # Dialog for editing and saving OCR results (styled)
    def __init__(self, datos):
        super().__init__()
        self.setWindowTitle("Scan Results")
        self.setWindowIcon(QIcon(resource("icono.ico")))
        self.resize(350, 200)
        self.editores = {}
        layout = QVBoxLayout()
        for campo, texto in datos.items():
            label = QLabel(f"{campo.capitalize()}:")
            label.setStyleSheet("font-weight: bold; margin-top: 10px;")
            editor = QTextEdit()
            editor.setPlainText(texto)
            editor.setFixedHeight(40)
            editor.setStyleSheet("background: #F5f5f5 ; border-radius: 5px;")
            layout.addWidget(label)
            layout.addWidget(editor)
            self.editores[campo] = editor
        btns_layout = QHBoxLayout()
        btn_guardar = QPushButton("Save")
        btn_guardar.setStyleSheet("background: #0078d7 ; color: white; font-weight: bold; padding: 8px; border-radius: 10px;")
        btn_guardar.clicked.connect(lambda: self.guardar_resultados(datos))
        btns_layout.addWidget(btn_guardar)
        layout.addLayout(btns_layout)
        self.setLayout(layout)
        self.setStyleSheet("""
            QDialog { background: #EDEDED ; }
            QLabel { font-size: 14px; }
        """)

    def guardar_resultados(self, datos):  # ✅ ESTE MÉTODO DEBE ESTAR DENTRO DE LA CLASE
                datos_actualizados = {
                    campo: editor.toPlainText()
                    for campo, editor in self.editores.items()
                }

                carpeta = "result"
                os.makedirs(carpeta, exist_ok=True)

                timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
                archivo = os.path.abspath(os.path.join(carpeta, f"result_{timestamp}.json"))

                with open(archivo, "w", encoding="utf-8") as f:
                    json.dump(datos_actualizados, f, ensure_ascii=False, indent=4)

                QMessageBox.information(self, "Guardado", f"Resultados guardados en:\n{archivo}")
                # 🧹 Limpiar los campos
                for editor in self.editores.values():
                    editor.clear()
                
                self.accept()



def capture_and_process_info():
    # Main function to capture, process, and show results
    try:
        capture_screen()
        extracted_text = process_image()
        areasfound = findareas(True, extracted_text)
        wordsfound = findwords(areasfound)
        if not AUTOCLEAN:
            with open(TEXT_JSON_PATH, "w", encoding="utf-8") as f:
                json.dump({"data": extracted_text}, f, indent=4)
        else:
            try:
                os.remove(TEXT_JSON_PATH)
            except FileNotFoundError:
                pass
        datos_unificados = {}
        if wordsfound:
            for item in wordsfound:
                datos_unificados.update(item)
            datos_unificados = afinar_resultados(datos_unificados)
        for campo in ["name", "lastname", "dob", "visit-type"]:
            datos_unificados.setdefault(campo, "")
        dialogo_resultado = ResultadosDialog(datos_unificados)
        dialogo_resultado.exec_()
    except Exception as e:
        error_details = traceback.format_exc()
        logging.error("An error occurred:\n%s", error_details)
        QMessageBox.critical(
            None,
            "Error",
            "An error occurred while processing the information. Please try again.",
        )

def create_tray_icon():
    # Creates the system tray icon and menu
    icon_path = resource("icono.ico")
    tray_icon = QSystemTrayIcon(QIcon(icon_path), app)
    menu = QMenu()
    capture_action = menu.addAction("Capture and Process")
    capture_action.triggered.connect(capture_and_process_info)
    if DEVMODE:
        predata = loadprevdata()
        if len(predata["data"]) > 0:
            capture_action = menu.addAction("Process data")
            capture_action.triggered.connect(findareas)
            capture_action = menu.addAction("dump info")
            capture_action.triggered.connect(dumpdata)
            capture_action = menu.addAction("dump area info")
            capture_action.triggered.connect(dumpareas)
            capture_action = menu.addAction("dump img info")
            capture_action.triggered.connect(markboxes)
    exit_action = menu.addAction("Exit")
    exit_action.triggered.connect(app.quit)
    tray_icon.setContextMenu(menu)
    tray_icon.show()
    dummy_widget = QWidget()
    dummy_widget.setWindowTitle("Hidden")
    dummy_widget.setAttribute(Qt.WA_DontShowOnScreen, True)
    dummy_widget.show()
    app.exec_()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    create_tray_icon()
    sys.exit(app.exec_())