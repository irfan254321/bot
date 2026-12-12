Taruh 1 contoh gambar crop (.png) per kelas UI dari screenshot 800x600 ke folder ini.
Nama file harus persis sesuai nama kelas di dataset/classes_ui.txt (boleh pakai akhiran __v2, __v3 jika ada variasi):

- banner_mode_keyboard.png
- banner_mode_mouse.png
- menu_npc_trade.png
- dialog_ok_btn.png
- btn_confirm_yes.png
- btn_repair_all.png
- tab_tunic.png
- item_gold_coin_1b.png
- box_gold_amount.png
- menu_teleport_dest.png
- tooltip_durability_red.png
- notice_gold_overflow.png

Lalu jalankan:
  python tools/auto_prelabel.py --mode ui-seed --images-dir dataset/raw_800x600/U3_tunic_gold_coin
