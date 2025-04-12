#!/usr/bin/env bash

find . -maxdepth 1 -type d ! -name "." -exec rm -rf {} \;
