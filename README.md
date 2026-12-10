# CubeStitch 方塊縫紉台

台達 DRV 六軸手臂 + Intel RealSense D435i (裝在手臂上) + 夾在夾爪上的白板筆:
把校正紙上任意擺放的方塊 (任意顏色、數量、排法、疊高、頂面有圖案) **頂面相接的縫**找出來,用筆沿著縫畫一遍 (像「縫合 / 點焊」)。

![介面](docs/ui.jpg)

- **一鍵縫合**:拍照 → 找縫 → 規劃 → 描繪 → 再拍照檢查 → 把偏差記起來下次自動修正
- **現場量高度**:不用事先知道方塊多高,深度相機量 (每個頂面平台分開量)。
  home 找完縫後**垂直下降 150 mm 近拍重量高度**:Delta_Arm 實測遠距離會把高度量矮 (5 mm 板量成 3.2),近一點才準
- **兩種描繪方式 (網頁切換)**:「一氣呵成」= 控制器連續 (RL 程式 MovL + PASS);「一針一線」= 逐點 MovL。連續不能用時自動退回逐點
- **叉叉校正,任何顏色的筆**:手臂畫 3×3 個 X,用前後照片的 Lab 色差找記號 (不必是深色筆),仿射擬合 紙面 → 手臂。
  可「背高度」:記住紙面接觸高度,之後校正不用人工找高度
- **掃描校正 (不畫記號)**:用最早的工作台 (灰綠板面、四角 ArUco 5×5 ID 1~4,不用護貝紙)。手臂在板子上方純平移拍約 10 張,
  用手臂位移 + 每個 tag 的影像 (光束法) 解出相機方向、tag 在板上的位置和 tag 真正的大小;深度和 IMU 重力方向做交叉檢查。
  人只要把筆尖對準一個 tag 外角、降到剛好碰到 (網頁 X / Y / Z 微調)。說明見 [docs/掃描校正.md](docs/掃描校正.md)
- **描繪同步動畫**:畫的時候,在相機俯視照片上即時顯示筆尖 (含高度視差的影子線),下筆的地方長出筆跡,
  正在畫的那條會亮起來;勾「🎥 跟著筆」畫面會放大跟著筆尖移動 (實機用手臂回報的位姿,約 12 Hz)
- **只點關鍵點 (測試模式)**:「描繪方式」選 **只點關鍵點**,按縫合時不畫線,只在接縫的端點、轉角、直線上每 ≤20 mm 點一下。
  每點都是空中移到正上方 → 垂直點下去 → 垂直抬起,筆不在表面拖,方塊沒黏在工作台上也不會被推動。
  點完再拍一張,量每個點實際落在哪 (整體偏移、垂直接縫的誤差、散布),畫面上標出每點誤差,整體偏移也會記成回饋
- **下筆高度確認**:相信深度 / 第一條確認 (之後套用) / 每條確認,網頁上用 ▲▼ 微調到剛好碰到
- **模擬模式**:沒有手臂和相機也能整套跑 (模擬手臂 + 模擬相機會把筆跡畫回影像),另有 Isaac Sim 渲染器交叉驗證

> 和前一個專案 Delta_Arm 的關係:只讀取它的資料 (相機內參、校正紙版面、實機照片、手臂暫存器、連續運動的做法),
> 程式、環境、介面都是新寫的。

## 安裝

需要 Python 3.10 (3.9~3.11 都可以;`pyrealsense2` 在 Windows 只有到 3.11)。

```powershell
git clone https://github.com/Rayyang800/cubestitch.git
cd cubestitch
powershell -ExecutionPolicy Bypass -File tools\setup.ps1
```

`setup.ps1` 有 conda 就建 `cubestitch` 環境,沒有就建 `.venv`,最後跑 `tools/check_env.py` 自我測試。
手動安裝:`conda env create -f environment.yml` 或 `pip install -r requirements.txt`。
Linux / macOS:`bash tools/setup.sh` (macOS 沒有 pyrealsense2,只能用模擬)。

## 使用

```powershell
conda activate cubestitch
python -m cubestitch            # 開網頁 http://127.0.0.1:8765 (預設模擬模式)
python -m cubestitch --real     # 實機
```

1. 模擬:右下角選場景 (照片 L 形、一排三個、疊高塔、2×2、斜放、高低差、隨機) → 按 **縫合**。
2. 實機流程:**✋ 夾筆** → 校正 → **縫合** → 收工按 **🖐 放開筆**。
   - **✋ 夾筆**:手臂回 home → 先扶住舊筆再按「張開」→ 放筆 (筆尖朝下、垂直、露出夾爪下方) → 按「夾緊」,倒數 3 秒手離開。
   - **校正**:護貝紙用 **✕ 叉叉校正**;最早的 ArUco 工作台先在右側「工作台」切到 **最早的板子**,再按 **📷 掃描校正**。
     兩種工作台的校正分開記。**每次重新夾筆後都要重做**:筆尖伸出的長度和位置都變了,
     程式會在畫面上方顯示「換過筆 · 要重做校正」,校正不沿用記憶的高度,縫合時「相信深度」也會改成「第一條確認」。
   - **縫合**:校正一次後,之後每次只要按 **縫合**。
   - **🖐 放開筆**:手臂回 home → 扶住筆 → 放開,夾爪保持張開。沒有筆時校正和縫合按鈕會擋住,提醒先夾筆。
   - 沒開網頁時也可以用 `python tools/grip_pen.py` 單獨控制夾爪 (o 張開 / g 夾緊,不動手臂)。
3. 任何時候按右下角 **■ 停 · 抬筆回家** (或 Esc):目前動作停下 → 抬筆 → 回 home。夾筆倒數中按停 = 不夾,夾爪保持張開。
   回 home 的路線:比紙面上方 150 mm 低才先垂直抬到那裡 → 關節移動 (MovP) 回 home。不在遠處直線抬到 home 的高度:手臂會伸直停住、教導器警報,而且停在伸直的姿勢時任何直線移動 (MovL) 都會被拒。
   手臂 15 秒沒動 (教導器警報、或沒接受指令) 程式就停下來說明,不會乾等 2 分鐘:先在教導器清除警報 (沒有警報就看模式 / 伺服),再按停 · 抬筆回家。

實機前請先確認 (詳見 [docs/實機檢查表.md](docs/實機檢查表.md)):
`python tools/check_env.py --camera --arm` (只讀,不動手臂)、速度設定、筆夾好、急停在手邊。

2026-12-10 第一次上實機遇到的問題 (USB、夾爪反向、手臂伸直警報、紙轉 180° 等),以及為什麼模擬沒抓到:
[docs/實機才發現的問題.md](docs/實機才發現的問題.md)。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `cubestitch/vision/` | 校正紙座標 (`paper.py`)、高度圖 (`height.py`)、接縫偵測 (`cubes.py`)、記號偵測 (`marks.py`)、筆跡檢查 (`inkcheck.py`) |
| `cubestitch/planner.py` | 接縫 → 筆畫:合併共線、串轉角、端點內縮、避開高牆、排序、換算手臂座標 |
| `cubestitch/motion.py` | 執行:抬筆移動、下筆確認、連續 / 逐點描繪、停止後抬筆回家 |
| `cubestitch/calib.py` | 叉叉校正 |
| `cubestitch/calib_scan.py` | 掃描校正 (ArUco 工作台,不畫記號) |
| `cubestitch/hw/` | Modbus 手臂 (`arm.py`)、控制器連續路徑 (`smooth.py`)、模擬手臂 |
| `cubestitch/camera.py` | RealSense / 重播 / 模擬相機 + 模擬世界 (筆跡、碰撞) |
| `cubestitch/jobs.py`, `server.py`, `web/` | 工作流程、網頁伺服器 (只用標準函式庫)、網頁 |
| `cubestitch/sim/` | 模擬場景、numpy 光線追蹤渲染、Isaac Sim 渲染、準確度評估 |
| `samples/` | Delta_Arm 的實機照片 (方塊、畫好記號的校正紙),測試用 |
| `data/` | 執行時產生:設定、記憶 (校正 / 回饋)、每次執行的照片與紀錄 (不進 git) |

## 測試與驗證

```powershell
python -m pytest                                   # 63 個測試,約 4 分鐘
python -m cubestitch.sim.evaluate --random 30      # 接縫偵測準確度 (numpy 渲染)
python -m cubestitch.sim.evaluate --snapshots data\isaac --blur   # Isaac 渲染的照片
python tools/depth_stability.py --all <Delta_Arm>\DRV-Modbus
uns   # 實機深度在同一位置重拍的浮動
```

Isaac Sim 渲染 (需要 Isaac Sim 6.x 的 Python,另外的環境):

```powershell
$env:OMNI_KIT_ACCEPT_EULA="YES"
<isaac python> -m cubestitch.sim.isaac_render --all --out data\isaac
```

目前結果 (詳見 [docs/方法與驗證.md](docs/方法與驗證.md)):

| 資料 | 接縫召回 | 誤報 | 側向偏差 平均 / 最大 |
|---|---|---|---|
| numpy 渲染,實機等級深度模糊 + 雜訊,36 個場景 | 70/71 (98.6%) | 0 | 0.45 / 1.07 mm |
| Isaac Sim 渲染 (乾淨深度),12 個場景 | 22/23 | 0 | 0.23 / 0.87 mm |
| Isaac Sim 渲染 + 深度模糊 | 22/23 | 0 | 0.24 / 0.47 mm |
| 實機照片:單顆方塊 (頂面有星星) | 1 個平台、0 條縫 (正確) | | 高度 28.9 mm |
| 實機照片:9 個筆畫記號 | 9/9 | | 和 Delta_Arm 的結果差 < 1 mm |
| 掃描校正 (模擬 ArUco 工作台,tag 印大 2%、板子轉 1.2°) | 16 個 tag 角 | | 換算誤差 0.28 / 0.53 mm,高度 < 0.2 mm |

**深度穩定度 (Delta_Arm 實機紀錄)**:同一位置重拍 (每張 15 幀中位數),紙面每個像素差 中位數 ~0.5 mm、95% ~1.5 mm,
但一整塊頂面的高度差只有 0.05~0.2 mm;同一個 5 mm 板量 3 次 3.20 ± 0.08 mm (home,520 mm) vs 4.89 ± 0.05 mm (下降 150 mm)。
也就是說:浮動很小,主要誤差是遠距離的**固定偏差**,多拍幾幀不會改善,靠近一點 (換視角) 才會 → 縫合時會下降近拍重量高度。

**還沒在實機上跑過** (手臂、相機、控制器連續模式都只在模擬測過)。

## 第三方

`cubestitch/third_party/deltaarm_smooth/` 的 Lua 程式來自 DanielYut/DeltaArm_Smooth,原 repo 沒有授權檔,
本專案經作者同意使用,見該資料夾的 [SOURCE.md](cubestitch/third_party/deltaarm_smooth/SOURCE.md)。
