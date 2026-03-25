[app]

# (str) Title of your application
 title = ThinRoll

# (str) Package name
 package.name = thinfilmarea

# (str) Package domain
 package.domain = org.openai.sandbox

# (str) Source code where the main.py lives
 source.dir = .

# (list) Source files to include
 source.include_exts = py,png,jpg,jpeg,kv,atlas,txt,md

# (list) Application requirements
 requirements = python3,kivy,numpy,pillow

# (str) Presplash background color
 presplash.color = #FFFFFF

# (str) Orientation
 orientation = portrait

# (list) Permissions
 android.permissions = READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE

# (int) Android API to use
 android.api = 34
 android.minapi = 24

# (str) Fullscreen
 fullscreen = 0

# (str) Entry point
 source.main = main.py

[buildozer]
 log_level = 2
 warn_on_root = 1
