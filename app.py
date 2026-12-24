"""RiceVision • Run with python -m streamlit run app.py."""
import base64
import io
import json
from html import escape
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
import streamlit as st
import vision as v

st.set_page_config(page_title="RiceVision · Mutu beras", page_icon="🌾", layout="wide")
ROOT, LABEL, CODES = v.ROOT, v.LABELS, v.CODES
DATA = json.loads((ROOT / "metrics.json").read_text())
SHORT = ("Normal", "Fusarium", "Berkecambah", "Berjamur", "Hama", "Patah", "Belum matang", "Benda asing")
DESCRIPTIONS = (
    "Butir utuh tanpa tanda cacat yang tampak pada kedua sisi.",
    "Permukaan berkerut atau berubah warna seperti pada kelas Fusarium.",
    "Ciri visual pada ujung butir menyerupai tanda perkecambahan.",
    "Pola bercak dan perubahan warna menyerupai contoh butir berjamur.",
    "Cekungan atau bagian permukaan yang terkikis menyerupai kerusakan akibat hama.",
    "Bentuk butir tidak utuh atau tampak bagian yang terpotong.",
    "Warna dan tekstur menyerupai contoh butir yang belum matang.",
    "Objek menyerupai bahan pengotor atau benda selain butir beras."
)
QUANT = ("RMS Contrast", "Entropy (bit)", "Sobel Gradient", "SSIM")
# Retain the field names used by previous JSON exports.
EXPORT_QUANT = ("Kontras RMS", "Entropi (bit)", "Gradien Sobel", "SSIM")
MODELS = [11,9,8,10,7,6,5,4,3,2,1]


def fmt(x, places=2):
    return f"{x:.{places}f}".replace(".", ",")


def pct(x):
    if 0 < x < .0001:
        return "&lt;0,01%"
    return fmt(100*x) + "%"


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def encode(img, ext=".png"):
    return cv2.imencode(ext, img)[1].tobytes()


def uri(img):
    return "data:image/png;base64," + base64.b64encode(encode(img)).decode()


def description(n):
    model = "ConvNeXt V2 Atto" if n >= 8 else "SVM · " + v.FEATURES[n-1]
    return f"E{n}  ·  {model}  ·  {v.METHODS[v.MODES[n-1]]}"


def title(text, note, small=True):
    tag = "h2" if small else "h1"
    html(f'<div class="{"section" if small else "hero"}"><div><{tag}>{text}</{tag}><p>{note}</p></div></div>')


@st.cache_data(show_spinner=False)
def stylesheet():
    s = (ROOT / "style.css").read_text(encoding="utf-8")
    for i in range(8):
        raw = (ROOT / "samples" / f"{i}.png").read_bytes()
        thumb = cv2.resize(v.decode(raw), (126,126), interpolation=cv2.INTER_AREA)
        s += f'.st-key-sample{i} button:before{{background-image:url("{uri(thumb)}")}}'
    return s


def set_example(i):
    st.session_state.example = i
    st.session_state.pop("personal", None)
    st.session_state.uploader += 1


def take_file():
    key = f"pic{st.session_state.uploader}"
    up = st.session_state.get(key)
    if up:
        st.session_state.personal = (up.name, up.getvalue())
    else:
        st.session_state.pop("personal", None)


def hsv_plot(hist):
    # The per-channel frequencies include the black background, just like E2.
    shapes = []
    for j, (color, name) in enumerate(zip(("#1b795c","#d48832","#607fc2"),("Hue (H)","Saturation (S)","Value (V)"))):
        off = 58+62*j
        values = np.sqrt(hist[j]/max(float(hist[j].max()), 1e-9))
        pts = " ".join(f"{92+k*1.47:.1f},{off-46*val:.1f}" for k,val in enumerate(values))
        shapes.append(f'<text x="0" y="{off-17}" fill="#415a50" font-size="12">{name}</text>'
                      f'<path d="M92 {off}H467" stroke="#d7e1db"/>'
                      f'<polygon points="92,{off} {pts} 467,{off}" fill="{color}" fill-opacity=".18"/>'
                      f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.4"/>')
    return '<svg viewBox="0 0 480 210" role="img" aria-label="Histogram frekuensi tiga kanal HSV">'+''.join(shapes)+''.join(
        f'<text x="{92+k*1.47}" y="201" text-anchor="middle" font-size="11" fill="#63786e">{k}</text>' for k in [0,64,128,192,255])+'</svg>'


def display_scores(n, scores, label):
    order = np.argsort(-scores)
    top = int(order[0])
    net = n >= 8
    value = lambda x: pct(x) if net else fmt(x,3)
    source = "Citra unggahan" if label is None else "Label asli · " + escape(LABEL[label])
    detail = f"Softmax probability · E{n}" if net else f"SVM decision score · E{n}"
    info = ("Skor tertinggi menentukan prediksi. Panjang batang menunjukkan posisi relatif terhadap rentang skor." if not net
            else "Nilai ini menunjukkan probabilitas prediksi untuk citra yang dipilih.")
    bars = ""
    for j in order[:3]:
        length = float(scores[j] if net else (scores[j]-scores.min())/max(np.ptp(scores),1e-8))
        bars += f'<div><div class="row barlabel"><span>{escape(LABEL[j])}</span><span>{value(scores[j])}</span></div><div class="track"><span class="{"win" if j==top else ""}" style="width:{length*100:.4f}%"></span></div></div>'
    html(f'<div class="diagnosis"><div class="row"><span class="eyebrow">Hasil klasifikasi</span><span class="chip">{source}</span></div>'
         f'<div><div class="row"><span class="pred">{escape(LABEL[top])}</span><span class="prob">{value(scores[top])}</span></div>'
         f'<div class="explain">{DESCRIPTIONS[top]}</div></div><div class="sep"></div><span class="note">{detail} · Tiga kelas teratas</span>{bars}<div class="note">{info}</div></div>')


def analysis():
    if "example" not in st.session_state:
        st.session_state.example = 0
        st.session_state.uploader = 0
    a,b = st.columns([4,1],vertical_alignment="center")
    with a:
        title("Analisis mutu beras","Pilih contoh GrainSet atau unggah citra dua sisi dari satu butir.",False)
    with b:
        with st.popover("Unggah citra", use_container_width=True):
            st.file_uploader("PNG atau JPEG · Maksimal 8 MB", type=["png","jpg","jpeg"],key=f"pic{st.session_state.uploader}",on_change=take_file)
            st.caption("Gunakan latar hitam dan satu objek yang sudah dipotong. Foto tumpukan beras tidak sesuai dengan data latih.")
    with st.container(key="gallery"):
        cells = st.columns(8)
        for i,col in enumerate(cells):
            chosen = i==st.session_state.example and "personal" not in st.session_state
            col.button(SHORT[i],key=f"sample{i}",type="primary" if chosen else "secondary",on_click=set_example,args=(i,),use_container_width=True,help=LABEL[i])
    if "personal" in st.session_state:
        label = None
        name,raw = st.session_state.personal
    else:
        label = st.session_state.example
        name = f"Contoh GrainSet · {LABEL[label]}"
        raw = (ROOT / "samples" / f"{label}.png").read_bytes()
    try:
        original = v.decode(raw)
    except ValueError as error:
        st.error(str(error))
        st.button("Kembali ke contoh",on_click=set_example,args=(0,))
        return
    available = v.available_models()
    choices = [n for n in MODELS if n in available]
    if len(choices) < len(MODELS):
        st.caption("Analisis menampilkan model yang terpasang. Untuk mengaktifkan ConvNeXt V2 Atto, ikuti petunjuk di README. Hasil 11 eksperimen tetap tersedia di tab Eksperimen.")
    x,y = st.columns([1.1,1])
    with x:
        n = st.selectbox("Model dan preprocessing", choices, format_func=description,key="model")
    with y:
        preview = st.selectbox("Tampilan citra",list(range(5)),format_func=lambda i: ("Input model",*v.METHODS)[i],key="preview")
    views = v.treatments(original)
    mode = v.MODES[n-1]
    shown = mode if not preview else preview-1
    reference = views[0]
    c,d = st.columns([1.1,1])
    with c:
        html(f'<div class="viewer"><div class="stage"><img alt="Butir beras · {v.METHODS[shown]}" src="{uri(views[shown])}"/>'
             f'<div class="viewtag">{v.METHODS[shown]}</div><div class="corner"></div><div class="corner r"></div></div>'
             f'<div class="caption"><span>{escape(name[:64])}</span><small>224 × 224 px</small></div></div>')
    with d:
        with st.spinner("Menghitung prediksi…"):
            scores = v.predict(n, views)
        display_scores(n,scores,label)
    if shown!=mode:
        st.caption(f"Pratinjau menampilkan {v.METHODS[shown]}. Prediksi E{n} tetap memakai {v.METHODS[mode]} sesuai pelatihan.")
    if label is None:
        st.caption(f"Ukuran unggahan {original.shape[1]} × {original.shape[0]} piksel. Prediksi selalu memilih salah satu dari delapan kelas, termasuk untuk masukan di luar GrainSet.")
    with st.expander("Lihat skor delapan kelas dan bandingkan model"):
        other = st.selectbox("Model pembanding",[i for i in choices if i!=n],format_func=description,key="second")
        s2 = v.predict(other,views)
        def colname(j):
            return f'E{j} · ' + ('Softmax probability' if j>=8 else 'Decision score')
        def show(j,x):
            return pct(x) if j>=8 else fmt(x,4)
        rows = ''.join(f'<tr><td>{escape(LABEL[k])}</td><td>{show(n,scores[k])}</td><td>{show(other,s2[k])}</td></tr>' for k in np.argsort(-scores))
        html(f'<div class="tbl"><table><thead><tr><th>Kelas</th><th>{colname(n)}</th><th>{colname(other)}</th></tr></thead><tbody>{rows}</tbody></table></div>')
        st.caption("Skor SVM dapat bernilai negatif. Bandingkan urutan kelas saat kedua model menggunakan skala berbeda.")
    title("Pengaruh preprocessing","Bandingkan perubahan kontras, tekstur, dan struktur pada butir yang sama.")
    stats = [v.metrics(img,reference) for img in views]
    cards = ""
    for i,img in enumerate(views):
        values = ''.join(f'<div class="row"><span>{label_}</span><strong>{fmt(z,4 if j==3 else 2)}</strong></div>' for j,(label_,z) in enumerate(zip(QUANT,stats[i])))
        cards += f'<div class="piccard {"active" if i==mode else ""}"><div class="thumb"><img alt="{v.METHODS[i]}" src="{uri(img)}"></div><div class="pictitle">{v.METHODS[i]}</div>{values}</div>'
    html(f'<div class="pics">{cards}</div>')
    st.caption("Bingkai hijau menandai perlakuan model aktif. SSIM mendekati 1 berarti struktur lebih mirip citra asli. Nilai dihitung pada citra keabuan.")
    title("Feature Extraction",f"Fitur di bawah dihitung dari tampilan {v.METHODS[shown]}. Ubah tampilan citra untuk membandingkan hasilnya.")
    hist = v.histogram(views[shown])
    feat, cells_hog = v.hog(views[shown])
    hog_img = v.hog_view(cells_hog)
    html(f'<div class="twoup"><div class="paper"><h3>HSV Histogram</h3>{hsv_plot(hist)}<p>768 ciri warna. Tinggi grafik memakai akar frekuensi relatif terhadap puncak tiap kanal.</p></div>'
         f'<div class="paper"><h3>Histogram of Oriented Gradients (HOG)</h3><div class="hog"><img alt="Visualisasi sel HOG" src="{uri(hog_img)}"></div><p>8.100 ciri gradien. Garis terang menunjukkan tepi lokal yang kuat.</p></div></div>')
    st.caption("Visualisasi HSV dan HOG menjelaskan ciri pada SVM. ConvNeXt V2 mempelajari ciri dari citra RGB.")
    result = dict(model=description(n),prediction=LABEL[int(scores.argmax())],actual=LABEL[label] if label is not None else None,
                  score_type="softmax" if n>=8 else "decision_function",scores=dict(zip(CODES,map(float,scores))),
                  preview=v.METHODS[shown],quality={m:dict(zip(EXPORT_QUANT,r)) for m,r in zip(v.METHODS,stats)})
    pack = io.BytesIO()
    with ZipFile(pack,"w",ZIP_DEFLATED) as z:
        for i,img in enumerate(views):
            z.writestr(("asli","bilateral","clahe","bilateral_clahe")[i]+".png",encode(img))
        z.writestr("hog.png",encode(hog_img))
        z.writestr("hasil.json",json.dumps(result,ensure_ascii=False,indent=2))
        for path,vec in [("HSV.csv",hist.T),("HOG.csv",feat)]:
            buf=io.StringIO()
            np.savetxt(buf,vec,delimiter=",",fmt="%.8g",header="H,S,V" if path=="HSV.csv" else "HOG",comments="")
            z.writestr(path,buf.getvalue())
    st.download_button("Unduh hasil analisis (.zip)",pack.getvalue(),file_name=f"RiceVision_E{n}.zip",mime="application/zip")


def experiments():
    title("Hasil eksperimen","GrainSet Rice · 30.962 citra · 24.767 latih, 3.095 validasi, 3.100 uji · Seed 42",False)
    summary = (("Konfigurasi","11"),("Kelas mutu","8"),("Validation F1 · E11","98,96%"),("Test F1 · E9","96,84%"))
    html('<div class="stats">'+''.join(f'<div class="paper"><div class="note">{k}</div><div class="stat">{v_}</div></div>' for k,v_ in summary)+'</div>')
    title("Perbandingan model","E7 dan E11 dipilih berdasarkan Macro F1 pada data validasi. E9 meraih Macro F1 tertinggi pada data uji.")
    table = ""
    for n,row in enumerate(DATA,1):
        cells = "".join(f'<td>{pct(row[k])}</td>' for k in ("valid","accuracy","precision","recall","f1"))
        table += f'<tr class="{"best" if n in (7,11) else ""}"><td>E{n}</td><td>{"ConvNeXt V2 Atto" if n>=8 else "SVM linear"}</td><td>{v.FEATURES[n-1]}</td><td>{v.METHODS[v.MODES[n-1]]}</td>{cells}</tr>'
    hdr = ("ID","Model","Features","Preprocessing","Validation F1","Accuracy","Precision","Recall","Test F1")
    html('<div class="tbl"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in hdr)+'</tr></thead><tbody>'+table+'</tbody></table></div>')
    st.caption("Empat kolom terakhir berasal dari data uji. Precision, recall, dan F1 dihitung dengan macro averaging. Baris hijau menunjukkan pilihan validasi.")
    title("Confusion Matrix","Baris menunjukkan kelas sebenarnya, kolom menunjukkan prediksi. Warna menunjukkan proporsi per baris.")
    e = st.selectbox("Konfigurasi eksperimen",MODELS,format_func=description,key="exp")
    mat = np.array(DATA[e-1]["matrix"])
    body = ""
    for j,r in enumerate(mat):
        cells = "".join(f'<td style="background:rgba({("22,114,85" if j==i else "227,136,59")},{(val/r.sum())**.5*.68:.3f})">{val}</td>' for i,val in enumerate(r))
        body += f'<tr><td>{escape(CODES[j])} · {escape(LABEL[j])}</td>{cells}</tr>'
    html('<div class="tbl matrix"><table><thead><tr><th>Actual / Predicted</th>'+''.join(f'<th>{escape(x)}</th>' for x in CODES)+'</tr></thead><tbody>'+body+'</tbody></table></div>')
    st.write(f"E{e} menghasilkan **{mat.sum()-mat.trace()} kesalahan** dari 3.100 citra uji. Sebanyak **{mat[0,2]} butir normal** diklasifikasikan sebagai berkecambah.")
    st.caption("Seluruh angka pada tab ini berasal dari notebook eksperimen.")


def guide():
    title("Panduan penggunaan","RiceVision mengklasifikasikan satu butir beras atau satu benda asing dalam satu citra.", False)
    st.markdown("""
**1. Pilih citra**

Pilih contoh di tab Analisis atau klik **Unggah citra** untuk membuka PNG/JPEG. Ikuti format GrainSet berupa dua sisi objek yang sama di atas latar hitam. Foto satu piring beras, objek yang bertumpuk, dan latar terang berada di luar kondisi pelatihan.

**2. Tentukan model**

Mulai dengan E7 untuk melihat hasil SVM dengan HSV dan HOG. Jika bobot ConvNeXt V2 Atto tersedia, bandingkan E11 (bilateral dan CLAHE) dengan E9 (bilateral). Model selalu memakai perlakuan yang sesuai saat pelatihan.

**3. Baca hasil**

ConvNeXt menampilkan *softmax probability*, sedangkan SVM menampilkan *decision score*. Nilai tertinggi menentukan kelas. Deskripsi di bawah prediksi merangkum ciri umum kelas dan tidak menunjukkan lokasi cacat yang terdeteksi. Aplikasi tidak menilai keamanan pangan.

**4. Bandingkan dan unduh**

Ubah tampilan citra untuk memeriksa histogram dan HOG tanpa mengganti model. Arsip hasil berisi empat citra, visualisasi HOG, nilai ciri CSV dari pratinjau, dan prediksi serta metrik dalam JSON.

**Image Processing**

Bilateral filter menggunakan diameter 5 dengan sigma warna dan spasial 50. CLAHE bekerja pada kanal L di CIELAB dengan kisi 8 × 8 dan clip limit 2,0. Histogram dihitung di HSV rentang penuh. HOG memakai citra 128 × 128, 9 orientasi, sel 8 × 8, blok 2 × 2, dan normalisasi L2-Hys.

**Sumber dan privasi**

Delapan contoh dipilih dari data uji yang dikenali dengan benar oleh E7, E9, dan E11. **Confusion Matrix** di tab Eksperimen menunjukkan kesalahan tiap model pada seluruh data uji. [GrainSet Rice v3](https://doi.org/10.6084/m9.figshare.22987292.v3) oleh L. Fan, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Citra diperkecil dan diproses untuk demonstrasi.

Unggahan diproses dalam memori server. Aplikasi tidak menulis unggahan ke disk dan tidak meneruskannya ke layanan prediksi lain.
""")


html("<style>"+stylesheet()+"</style>")
html("""<div class="brand"><svg viewBox="0 0 44 44" aria-hidden="true"><rect width="44" height="44" rx="13" fill="#135d49"/><path d="M12 35Q16 24 32 10" fill="none" stroke="#def4ae" stroke-width="1.8" stroke-linecap="round"/><g fill="#def4ae"><ellipse cx="28" cy="13" rx="4" ry="8" transform="rotate(46 28 13)"/><ellipse cx="17" cy="18" rx="3.5" ry="7" transform="rotate(12 17 18)"/><ellipse cx="26" cy="26" rx="3.6" ry="8" transform="rotate(68 26 26)"/></g></svg><span>Rice<b>Vision</b></span><div class="topmeta"><span class="dot"></span>GrainSet Rice &nbsp;·&nbsp; 8 kelas</div></div>""")
main,results,help_tab = st.tabs(["Analisis", "Eksperimen", "Panduan"])
with main:
    analysis()
with results:
    experiments()
with help_tab:
    guide()
html('<div class="foot"><span>RiceVision</span><span>Pengolahan Citra Digital &nbsp; · &nbsp; <a href="https://doi.org/10.6084/m9.figshare.22987292.v3">GrainSet Rice v3</a></span></div>')
