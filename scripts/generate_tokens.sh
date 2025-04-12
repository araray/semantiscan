#!/usr/bin/env bash

find . -type f -name "*Lexer.g4" -exec java -jar /av/avalon/apps/antlr4/antlr-4.13.2-complete.jar -Dlanguage=Python3 {} \;
