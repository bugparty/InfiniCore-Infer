## environment setup
first install xmake by 
```bash
yes | sudo add-apt-repository ppa:xmake-io/xmake
sudo apt update
sudo apt install xmake
 ```
you need to clone and compile https://github.com/bugparty/InfiniCore.git

```bash
cd ~
clone https://github.com/bugparty/InfiniCore.git
cd InfiniCore
xmake --root
xmake install --root
```

after that, go back to the project root folder

execute `xmake --root && xmake install --root`