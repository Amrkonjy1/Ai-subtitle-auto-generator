# Custom subtitle fonts (optional)

The app picks a font per subtitle language that already ships with Windows
or macOS (and with the Noto packages on Linux). If subtitles render as empty
boxes, or you want a different look:

1. Put the `.ttf` / `.otf` files in this folder, for example from
   [Google Noto](https://fonts.google.com/noto) (Noto Sans Arabic,
   Noto Sans JP, Noto Sans SC, Noto Sans KR, Noto Sans Thai...).
2. Optionally set the font's family name in `.env` to use it for every language:

   ```env
   SUBTITLE_FONT=Noto Sans Arabic
   ```

Files here are used only by the burn step and are not committed to git.
