# 來源

- 作者:DanielYut,https://github.com/DanielYut/DeltaArm_Smooth (經由 fork https://github.com/Rayyang800/deltaarm_smooth)
- 版本:commit 7b6995b (2026-11-19),經 Delta_Arm 專案修改 (VER 2:取消旗標 0x1004、點位讀回連姿態比對)
- 授權:**原 repo 沒有 LICENSE 檔**。Rayyang800 表示持有作者同意使用的對話紀錄 (紀錄不公開)。
  這是給本專案的同意,不等於開源授權;其他人要沿用這兩個 Lua 檔請先問原作者。
  本 repo 其他程式碼日後若加上開源授權,也**不包含**這個資料夾。

## 檔案

| 檔案 | 用途 |
|---|---|
| `loader.lua` | 裝在控制器 RL ID 900,接收從 Modbus 上傳的 Lua 並執行 |
| `path_runner.lua` | 由 `cubestitch/hw/smooth.py` 上傳,讀點位表後用 MovL + PASS() 連續走完整條折線 |

## 控制器一次性設定 (現場做,程式不會自動做)

1. DRAStudio 開一個 RL 專案,把 `loader.lua` 貼進 main.lua,下載到 RL ID 900 (先確認 900 沒有別人的專案)。
2. 教模板點 P1:UF0 / TF0,平常垂直描繪的姿態。
3. 確認點位表 501 號以後沒有教好的點 (會被覆蓋)。
4. 控制器切 T2 (按住三段開關) 或 Auto。

注意:loader 會執行任何從 Modbus 送進去的 Lua,只在實驗室內網用。
