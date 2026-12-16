-- Main-paper request mix, shared by stationary and non-stationary runners:
-- search 35%, recommendation 20%, reservation 30%, login 15%.
-- The Python runner controls the request-rate schedule.
local socket = require("socket")
math.randomseed(socket.gettime() * 1000)
math.random(); math.random(); math.random()

local function get_user()
  local id = math.random(0, 500)
  local user_name = "Cornell_" .. tostring(id)
  local password = ""
  for _ = 0, 9, 1 do
    password = password .. tostring(id)
  end
  return user_name, password
end

local function dates()
  local in_date = math.random(9, 23)
  local out_date = math.min(30, in_date + math.random(1, 5))
  return string.format("2015-04-%02d", in_date),
         string.format("2015-04-%02d", out_date)
end

local function coordinates()
  local lat = 38.0235 + (math.random(0, 481) - 240.5) / 1000.0
  local lon = -122.095 + (math.random(0, 325) - 157.0) / 1000.0
  return lat, lon
end

local function search_hotel()
  local in_date, out_date = dates()
  local lat, lon = coordinates()
  local path = "/hotels?inDate=" .. in_date .. "&outDate=" .. out_date ..
               "&lat=" .. tostring(lat) .. "&lon=" .. tostring(lon)
  return wrk.format("GET", path, {}, nil)
end

local function recommend()
  local coin = math.random()
  local requirement = coin < 0.33 and "dis" or (coin < 0.66 and "rate" or "price")
  local lat, lon = coordinates()
  local path = "/recommendations?require=" .. requirement ..
               "&lat=" .. tostring(lat) .. "&lon=" .. tostring(lon)
  return wrk.format("GET", path, {}, nil)
end

local function reserve()
  local in_date, out_date = dates()
  local lat, lon = coordinates()
  local hotel_id = tostring(math.random(1, 80))
  local user_id, password = get_user()
  local path = "/reservation?inDate=" .. in_date .. "&outDate=" .. out_date ..
               "&lat=" .. tostring(lat) .. "&lon=" .. tostring(lon) ..
               "&hotelId=" .. hotel_id .. "&customerName=" .. user_id ..
               "&username=" .. user_id .. "&password=" .. password .. "&number=1"
  return wrk.format("POST", path, {}, nil)
end

local function user_login()
  local user_name, password = get_user()
  local path = "/user?username=" .. user_name .. "&password=" .. password
  return wrk.format("POST", path, {}, nil)
end

request = function()
  local coin = math.random()
  if coin < 0.35 then
    return search_hotel()
  elseif coin < 0.55 then
    return recommend()
  elseif coin < 0.70 then
    return user_login()
  end
  return reserve()
end
