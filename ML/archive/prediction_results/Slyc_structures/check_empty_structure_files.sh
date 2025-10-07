#!/bin/bash

# Find all structure_file directories one level down, and check if they are empty
find . -mindepth 2 -maxdepth 2 -type d -name "structure_file" | while read dir; do
  if [ -z "$(ls -A "$dir")" ]; then
    echo "$dir is empty"
  fi
done
