import sys
import yaml


def read_yaml_value(file_path, key):
    with open(file_path, "r") as file:
        data = yaml.safe_load(file)
        if key not in data:
            print(f"Key '{key}' not found in {file_path}")
            return

        value = data.get(key)
        # For YAML null, print empty string so shell callers can treat it as "not set".
        if value is None:
            print("")
        else:
            print(value)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python read_yaml.py <file_path> <key>")
        sys.exit(1)

    file_path = sys.argv[1]
    key = sys.argv[2]
    read_yaml_value(file_path, key)
