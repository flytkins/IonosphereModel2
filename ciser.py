alphabet = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
n = len(alphabet)

word = input("Введите слово: ").upper()

print(f"\n{'Ключ':<6} {'Результат'}")
print("-" * 40)

for key in range(n):
    result = ""
    for char in word:
        if char in alphabet:
            result += alphabet[(alphabet.index(char) - key) % n]
        else:
            result += char
    print(f"n={key:<4} {result}")