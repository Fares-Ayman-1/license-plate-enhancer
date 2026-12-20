# License Plate Enhancer

![الواجهة (الثيم الغامق)](docs/screenshots/gui-dark.png)

<div dir="rtl">

# طريقة التشغيل

**1. نزّل LPBlur** (`LPBlur.zip`، 107 MB) من لينك Google Drive في https://github.com/haoyGONG/LPDGAN وفكّه جوّه `data/`:

```
data/LPBlur/
  blur/    sharp/        (10,408 زوج، نفس اسم الصورة في الفولدرين)
```

البرنامج بيقسم الصور لوحده: 80% train (لاختيار الـ parameters بس) و 20% test (للقياس بس)، ومفيش صورة في الاتنين.

**2. سطّب المكتبات:**

```
pip install -r requirements.txt
```

**3. شغّل:**

```
python main.py --data data/LPBlur
python report.py
```

**4. هيطلعلك:** `results/` (الجداول والصور)، و `Report.docx`، و `Presentation.pptx`.

جوّه `results/`:
- `summary.csv` و `by_light.csv`: MSE, MAE, PSNR, SSIM, Edge + Sharpness و Noise لكل طريقة
- `degradation.csv` و `intensity_distribution.png`: تحليل الـ blur والإضاءة على كل صور الـ test
- `comparison.png` و `examples/`: مقارنة 10 لوحات (كل صورة بحجمها الكامل جوّه examples)
- `examples.csv`: الـ 10 لوحات ونص كل لوحة (لو `plate_info.txt` موجود)

لو الـ test فيه أقل من 500 صورة، البرنامج هيطبع WARNING (المشروع طالب 500 على الأقل).

**5. بإيدك:** اكتب أسماء الفريق، واملأ جدول قراءة الحروف (Character readability)، وراجع الـ Discussion على الصور.

# الملفات

| الملف | بيعمل إيه |
|---|---|
| methods.py | الطرق نفسها (8 طرق: HE, CLAHE, Gamma, Retinex, Gaussian, Median, Unsharp, Wiener) |
| main.py | يقرا الصور، يختار الـ parameters من train، يقيس على 500 صورة من test |
| report.py | يعمل التقرير والعرض من النتايج |
| gui.py | واجهة لتجربة الطرق على صورة واحدة |

</div>

<div dir="rtl">

# الواجهة (GUI)

```
python gui.py
```

افتح صورة blur (وصورة sharp لو عايز الأرقام)، اختار الـ technique، وحرّك الـ sliders والنتيجة بتتحدّث على طول. زرار **Compare all** بيعرض جدول لكل الطرق. لو شغّلت `main.py` قبلها، الـ sliders بتبدأ من الـ parameters اللي اتختارت من الـ train.

الواجهة بستايل Quantro AI (navy / cream / gold) واللوجو في `assets/`. خطوط البراند (Sora و Hanken Grotesk و JetBrains Mono)
لو حطيت ملفات الـ `.ttf` بتاعتها في فولدر `fonts/` هتشتغل لوحدها من غير تسطيب، ولو مش موجودة هيستخدم Segoe UI.
فيها ثيم فاتح وغامق: زرار الشمس/القمر في الهيدر (أو Ctrl+T) بيبدّل بينهم بأنيميشن دائري، وتقدر تفتحها فاتحة من الأول بـ `python gui.py --light`.

## صور من الواجهة

**التبديل بين الثيمين** (Ctrl+T أو زرار الشمس/القمر):

![أنيميشن التبديل بين الثيم الغامق والفاتح](docs/screenshots/theme-switch.gif)

| غامق | فاتح |
|---|---|
| ![الواجهة بالثيم الغامق](docs/screenshots/gui-dark.png) | ![الواجهة بالثيم الفاتح](docs/screenshots/gui-light.png) |
| ![Compare all بالثيم الغامق](docs/screenshots/compare-dark.png) | ![Compare all بالثيم الفاتح](docs/screenshots/compare-light.png) |

فوق: الـ Before / After بخط فاصل بتسحبه، والـ sharp reference، والـ histogram، والأرقام مقارنةً بالصورة الـ blur.
تحت: **Compare all**، كل الطرق على نفس اللوحة، والإطار الذهبي على أحسن SSIM.

</div>
