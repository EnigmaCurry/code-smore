Code Smore: the web app, to run on your own computer, offline
=============================================================

It copies morse code from the microphone, a sound adapter or a recording.
Everything is decoded on this computer; nothing is sent anywhere.

1. Start it

   Linux or macOS:  run ./start.sh
   Windows:         double-click start.bat

   This serves the folder to this computer only (127.0.0.1) and opens the app
   in your browser. It needs Python 3 or Node.js. Close the window, or press
   Ctrl+C, to stop it.

   Opening index.html by itself does not work: browsers load WebAssembly and
   give the microphone only to pages from http://localhost or https://, not
   from file://.

2. Or serve the folder with any static web server

   node serve.mjs                              (add a port, and --open)
   python3 serve.py                            (the same)
   python3 -m http.server 8080 -b 127.0.0.1
   Caddy, nginx, and so on

   Then open http://localhost:8080/. To use the microphone from another
   address than localhost, the server needs https.

https://github.com/EnigmaCurry/code-smore, MIT license
