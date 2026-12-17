# 3D Model Studio (Zero-Storage Multi-Engine AI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aytekeorazaliyew314-byte/3d-model/blob/main/notebooks/Colab_Launch.ipynb)

Жеке, **тегін әрі шексіз (без лимит)** 2D суреттен **реалистік PBR текстуралы `.glb`** 3D модельдер жасайтын веб-платформа.

### Негізгі ерекшеліктері
- **4 ашық кодты 3D нейрожелі бір жерде:**
  - **Tencent Hunyuan3D-2** *(Тегін T4-те 2mini режимімен тұрақты істейді + жоғары деталь)*
  - **Microsoft TRELLIS** *(PBR текстура + дәл бет-әлпет, MIT лицензия)*
  - **VAST-AI TripoSG** *(T4 GPU-да жылдам детальді геометрия)*
  - **VAST-AI TripoSR** *(5–10 секундта жылдам нәтиже, 6 GB+ GPU)*
- **Zero-Storage (Ештеңені сақтамайды):**
  - Суреттен 3D модель жасалған бойда түпнұсқа сурет **бірден өшіріледі**.
  - **«Жүктеп алу (.glb)»** батырмасын басқан сәтте `.glb` файл да серверден **автоматты түрде толық өшіріледі**.
- **3 тілді интерфейс:** Қазақша (KK), Русский (RU), English (EN) + браузерде 360° алдын ала қарау.

---

## 1-жол: Google Colab (1-ақ батырмамен!)
1. Жоғарыдағы **«Open In Colab»** батырмасын басыңыз.
2. Мәзірден **`Runtime → Change runtime type → T4 GPU`** таңдаңыз.
3. Жалғыз **▶ (Play)** батырмасын **1 рет** басыңыз → 2–3 минуттан кейін шыққан жасыл **«🚀 3D ПЛАТФОРМАНЫ АШУ»** батырмасын басыңыз!

## 2-жол: Kaggle (Аптасына 30 сағат ТЕГІН 2×T4 = 30 GB GPU!)
1. [Kaggle Notebooks](https://www.kaggle.com/code) бетінде `File -> Import Notebook` арқылы `notebooks/Kaggle_Launch.ipynb` файлын ашыңыз.
2. **Accelerator: `GPU T4 x2`** және **Internet: `ON`** қосыңыз.
3. Жалғыз ұяшықты іске қосып, шыққан `https://....trycloudflare.com` сілтемесін ашыңыз!

## 3-жол: Жеке RTX ПК / RunPod / Vast.ai (Docker)
```bash
git clone https://github.com/aytekeorazaliyew314-byte/3d-model.git
cd 3d-model
bash scripts/setup_engines.sh hunyuan
USE_TUNNEL=0 PORT=7860 bash scripts/start.sh
```
