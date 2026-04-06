import requests

url = r'https://www.indiacode.nic.in/bitstream/123456789/16737/1/70.the_maharashtra_unemployment_allowance_payment_of_workmen_in_factories_%28for_temporary_period%29_act%2c_1976.pdf#search=.pdf'   # <-- replace with your PDF link
file_name = "download.pdf"

print("Downloading...")

response = requests.get(url)

with open(file_name, "wb") as file:
    file.write(response.content)

print("Download complete ✔")

