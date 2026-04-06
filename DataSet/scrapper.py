from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import Select
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time 
import requests

chrome_options = Options()
chrome_options.add_argument("--start-maximized")
service = Service()
 
driver = webdriver.Chrome(service=service, options=chrome_options)
driver.get("https://www.indiacode.nic.in/handle/123456789/1362/simple-search?page-token=e56dd729c655&page-token-value=61078820c059ae6d56ecfb5fc7e817c5&nccharset=94C1BF16&query=all&searchradio=all")
time.sleep(2)


wait = WebDriverWait(driver, 10)
# select_element = wait.until(
#     EC.element_to_be_clickable((By.NAME, "myTableSection_length"))
# )
# Select(select_element).select_by_value("100")
# time.sleep(2) 
while(1):
  pdfs=driver.find_elements(By.XPATH,"//*[@id='myTableSection']/tbody/tr/td/p/a")
  for i in range(1,101):
    print(i)
    original_tab = driver.current_window_handle 
    try:
      wait = WebDriverWait(driver, 10)
      select_element = wait.until(
          EC.element_to_be_clickable((By.NAME, "myTableSection_length"))
      )
      Select(select_element).select_by_value("50")
      time.sleep(1)
      Select(select_element).select_by_value("100")
      time.sleep(2) 
      pdf=driver.find_element(By.XPATH,f"//*[@id='myTableSection']/tbody/tr[{i}]/td/p/a")
      driver.execute_script("arguments[0].scrollIntoView(true);", pdf)
      print(pdf.text)
      
      title = pdf.text.strip()
      
      pdf.click()
      time.sleep(2)
      url=driver.find_element(By.XPATH, f"//a[contains(translate(normalize-space(.), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), '{title.lower()}')]")
      pdf_url = url.get_attribute("href")
      print("URL:", pdf_url)

      with open("url.txt", "a") as file:
          file.write(pdf_url + "\n")
    except:
      print("no pdf")
       
    
    # driver.close()  # If you want to close the new tab (optional)
    driver.back()
    
    # driver.switch_to.window(original_tab)
    # time.sleep(2)
  # print(len(pdfs))
     
  try:
    next= driver.find_element(By.XPATH,"//a[@id='myTableSection_next']")
    next.click()
    time.sleep(2)
     
  except:
    print("no next button")
    break
 