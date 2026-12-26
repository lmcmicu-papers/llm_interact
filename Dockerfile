##
# llm_interact - a handy tool for communicating with large language models using Python
# Copyright (C) 2025 Michael E. Cuffaro
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
##

# This Dockerfile has been tested on a Raspberry Pi 5 running
# Debian GNU/Linux 12 (bookworm) with the following output for the `uname -a` command:
# Linux eilonwy 6.12.47+rpt-rpi-2712 #1 SMP PREEMPT Debian 1:6.12.47-1+rpt1~bookworm (2025-09-16) aarch64 GNU/Linux
#
# If you are using different hardware you should replace 'ollama-linux-arm64.tgz' below with the appropriate
# `.tgz` file from https://github.com/ollama/ollama/releases.
#
# For more on using docker with Ollama see:
# https://docs.ollama.com/linux

FROM debian:trixie
CMD ["ollama", "serve"]

# Install needed packages
RUN apt-get update && apt-get upgrade -y && apt-get install -y wget python3 python3-pip sqlite3 zstd

# Uncomment one of the below to either download the Ollama archive using wget or copy it from the host:
# COPY ollama-linux-arm64.tar.zst ./
RUN wget -nv https://github.com/ollama/ollama/releases/download/v0.40.25/ollama-linux-arm64.tar.zst

# Install Ollama:
RUN unzstd ollama-linux-arm64.tar.zst
RUN tar -C /usr -xf ollama-linux-arm64.tar
RUN rm ollama-linux-arm64.tar

# Install python development packages:
RUN python3 -m pip config set global.break-system-packages true

# Install the Ollama python libraries and hello_world.py
COPY Makefile ./
COPY requirements.txt ./
RUN pip3 install -r requirements.txt
